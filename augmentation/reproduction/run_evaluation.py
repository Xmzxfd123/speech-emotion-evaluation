"""Concurrent, resumable API evaluation. Keys are read only at runtime, never exported."""
import argparse, base64, concurrent.futures as cf, hashlib, json, math, re, threading, time, wave
from datetime import datetime, timezone
from pathlib import Path
import requests, websocket, numpy as np
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'evaluation'
EMOTIONS=['anger','disgust','fear','happy','neutral','sad']
MODELS=[{'id':'qwen3.8-omni-flash','requested':'qwen3.8-omni','provider':'qwen','task':'emotion'},
        {'id':'qwen3.5-omni-flash','requested':'qwen3.5-omni-flash','provider':'qwen','task':'emotion'},
        {'id':'qwen3-omni-30b-a3b-captioner','requested':'qwen3-omni-captioner','provider':'qwen','task':'acoustic'},
        {'id':'stepaudio-3-realtime','requested':'step-audio3-realtime','provider':'step','task':'emotion'}]
LOCK=threading.Lock()
RATE_LOCKS={m['id']:threading.Lock() for m in MODELS}
LAST_START={m['id']:0.0 for m in MODELS}
RETRY_HTTP=False
def throttle(model):
    # Per-model starts <= 24/min for 3.5; <= 50/min for the others.
    interval=2.5 if model['id']=='qwen3.5-omni-flash' else 1.2
    with RATE_LOCKS[model['id']]:
        time.sleep(max(0,interval-(time.monotonic()-LAST_START[model['id']])))
        LAST_START[model['id']]=time.monotonic()
def now():return datetime.now(timezone.utc).isoformat()
def keys():
    s=(ROOT/'api-key.txt').read_text()
    return {p:re.search(p+r':\s*(\S+)',s).group(1) for p in ['qwen','step']}
def redact(s):
    for k in keys().values():s=s.replace(k,'[REDACTED]')
    return s
def strict_json(raw):
    def pairs(xs):
        d={}
        for k,v in xs:
            if k in d:raise ValueError('duplicate_key')
            d[k]=v
        return d
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite')))
def validate(raw,task):
    try:obj=strict_json(raw)
    except Exception as e:return None,False,False,'invalid_json: '+str(e)[:150]
    if task=='emotion':
        valid=isinstance(obj,dict) and set(obj)=={'emotion','evidence','confidence'} and obj['emotion'] in EMOTIONS and isinstance(obj['evidence'],str) and bool(obj['evidence'].strip()) and type(obj['confidence']) in (int,float) and 0<=obj['confidence']<=1
    else:
        # Full schema is separately persisted; jsonschema validates nested objects.
        from jsonschema import validate as check
        try: check(obj,json.loads((OUT/'acoustic_schema.json').read_text()));valid=True
        except Exception as e:return obj,True,False,'invalid_schema: '+str(e)[:200]
    return obj,True,valid,None if valid else 'invalid_schema'
def qwen_call(model,audio,prompt,key):
    content=[{'type':'input_audio','input_audio':{'data':'data:audio/wav;base64,'+base64.b64encode(audio).decode(),'format':'wav'}},{'type':'text','text':prompt}]
    payload={'model':model['id'],'messages':[{'role':'user','content':content}],'modalities':['text'],'stream':True,'stream_options':{'include_usage':True},'max_tokens':4096 if model['task']=='acoustic' else 1536,'temperature':0}
    if model['task']=='emotion':payload['enable_thinking']=False
    url='https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
    events=[];text='';usage={};returned=None
    with requests.post(url,json=payload,headers={'Authorization':'Bearer '+key},stream=True,timeout=(15,90)) as r:
        if r.status_code!=200:return {'http_status':r.status_code,'error':redact(r.text)[:4000],'raw_text':'','events':[]}
        for line in r.iter_lines():
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if data==b'[DONE]':break
            event=json.loads(data);events.append(event)
            if event.get('error'):return {'http_status':200,'error':json.dumps(event['error']),'raw_text':text,'events':events}
            returned=event.get('model',returned)
            if event.get('usage'):usage=event['usage']
            for c in event.get('choices',[]):text+=c.get('delta',{}).get('content') or ''
    return {'http_status':200,'raw_text':text,'usage':usage,'returned_model':returned,'events':events,'parameters':{k:v for k,v in payload.items() if k!='messages'}}
def step_call(model,audio_path,prompt,key):
    with wave.open(str(audio_path),'rb') as w:
        sr=w.getframerate();channels=w.getnchannels();width=w.getsampwidth();pcm=w.readframes(w.getnframes())
    if width!=2:raise ValueError('PCM16 required')
    x=np.frombuffer(pcm,dtype='<i2').astype(np.float64).reshape(-1,channels).mean(axis=1)
    if sr!=24000:
        g=math.gcd(sr,24000);x=resample_poly(x,24000//g,sr//g)
    pcm=np.clip(np.rint(x),-32768,32767).astype('<i2').tobytes()
    ws=websocket.create_connection('wss://api.stepfun.com/v1/realtime?model='+model['id'],header=['Authorization: Bearer '+key],timeout=60)
    events=[];raw='';usage={}
    def send(t,**kwargs):ws.send(json.dumps({'type':t,**kwargs}))
    def receive():
        e=json.loads(ws.recv());events.append(e)
        if e.get('type')=='error':raise RuntimeError(json.dumps(e,ensure_ascii=False))
        return e
    try:
        receive()
        session={'modalities':['text'],'instructions':prompt,'input_audio_format':'pcm16','turn_detection':None,'temperature':0.6,'max_response_output_tokens':1536}
        send('session.update',session=session)
        while receive().get('type')!='session.updated':pass
        for i in range(0,len(pcm),48000):send('input_audio_buffer.append',audio=base64.b64encode(pcm[i:i+48000]).decode())
        send('input_audio_buffer.commit')
        send('response.create',response={'modalities':['text']})
        deadline=time.monotonic()+100
        while time.monotonic()<deadline:
            e=receive();kind=e.get('type')
            if kind in ['response.text.delta','response.audio_transcript.delta']:raw+=e.get('delta','')
            if kind=='response.done':
                resp=e.get('response',{});usage=resp.get('usage',{})
                if not raw:
                    for item in resp.get('output',[]):
                        for part in item.get('content',[]):raw+=part.get('text',part.get('transcript',''))
                if resp.get('status') not in ['completed',None]:return {'error':json.dumps(resp.get('status_details',resp)),'raw_text':raw,'events':events,'usage':usage}
                return {'raw_text':raw,'events':events,'usage':usage,'returned_model':model['id'],'parameters':session,'http_status':101}
        raise TimeoutError('response deadline')
    finally:ws.close()
def evaluate(model,sample):
    sid=sample['sample_id'];path=OUT/'results'/model['id']/f'{sid}.json';path.parent.mkdir(parents=True,exist_ok=True)
    previous=json.loads(path.read_text()) if path.exists() else None
    if previous and not (RETRY_HTTP and (previous.get('http_status') in [429,500,502,503,504] or previous.get('error','').startswith(('Connection','Read timed out')))):return previous
    if previous:
        archive=OUT/'attempts'/model['id'];archive.mkdir(parents=True,exist_ok=True)
        (archive/f"{sid}_{previous['started_at'].replace(':','-')}.json").write_text(json.dumps(previous,ensure_ascii=False,indent=2))
    throttle(model)
    started=now();t=time.monotonic();prompt=(OUT/('情绪识别提示词.txt' if model['task']=='emotion' else '声学线索标注提示词.txt')).read_text();audio_path=OUT/sample['audio']
    try:
        key=keys()[model['provider']]
        result=qwen_call(model,audio_path.read_bytes(),prompt,key) if model['provider']=='qwen' else step_call(model,audio_path,prompt,key)
    except Exception as e:result={'error':redact(str(e))[:4000],'raw_text':'','events':[]}
    obj,json_valid,valid,err=validate(result.get('raw_text',''),model['task'])
    record={'sample_id':sid,'model':model['id'],'requested_model':model['requested'],'task':model['task'],'started_at':started,'finished_at':now(),'latency_seconds':round(time.monotonic()-t,4),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'audio_sha256':sample['sha256'],'json_valid':json_valid,'schema_valid':valid,'parsed':obj,**result}
    record['attempt_number']=(previous.get('attempt_number',1)+1) if previous else 1
    if not record.get('error') and err:record['error']=err
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2))
    with LOCK:print(json.dumps({'sample_id':sid,'model':model['id'],'valid':valid,'http':record.get('http_status'),'error':record.get('error','')[:220],'latency':record['latency_seconds']},ensure_ascii=False),flush=True)
    return record
def main():
    global RETRY_HTTP
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=512);p.add_argument('--workers',type=int,default=2);p.add_argument('--models',nargs='*');p.add_argument('--retry-http',action='store_true');args=p.parse_args();RETRY_HTTP=args.retry_http
    samples=json.loads((OUT/'manifest.json').read_text())[:args.limit]
    blocked=json.loads((OUT/'blocked_models.json').read_text()) if (OUT/'blocked_models.json').exists() else {}
    models=[m for m in MODELS if (not args.models or m['id'] in args.models) and blocked.get(m['id'],{}).get('status')!='cancelled']
    if not models:raise SystemExit('No active models selected')
    (OUT/'models.json').write_text(json.dumps(MODELS,ensure_ascii=False,indent=2))
    # Separate pools ensure all models start together and each has independent bounded concurrency.
    def run_model(m):
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(lambda s:evaluate(m,s),samples))
    with cf.ThreadPoolExecutor(max_workers=len(models)) as pool:list(pool.map(run_model,models))
if __name__=='__main__':main()
