"""Anonymous thinking, unanimous-label, reference and multi-part API evaluation."""
import argparse,base64,concurrent.futures as cf,hashlib,json,math,random,time,wave
from pathlib import Path
import numpy as np,requests,websocket
from scipy.signal import resample_poly
from run_evaluation import ROOT,keys,redact,validate,strict_json,now
from run_augmentation import MODELS,Limiter,atomic
OUT=ROOT/'evaluation/advanced'
STAGES=['single','reference','multi2','multi3']
def jobs(stage):
    if stage=='thinking':return json.loads((ROOT/'evaluation/manifest.json').read_text())
    if stage.startswith('multi'):return [s for s in json.loads((OUT/'mixtures.json').read_text()) if s['part_count']==int(stage[-1])]
    return json.loads((OUT/'manifest.json').read_text())
def inputs(stage,s):
    paths=[ROOT/'evaluation'/s['audio']] if stage=='thinking' else ([OUT/s['reference']['audio'],OUT/s['audio']] if stage=='reference' else [OUT/s['audio']])
    prompt=(ROOT/'情绪识别提示词.txt').read_text() if stage=='thinking' else (OUT/'prompts'/(stage+'.txt')).read_text()
    return paths,prompt
def check(raw,stage):
    if not stage.startswith('multi'):return validate(raw,'emotion')
    try:o=strict_json(raw)
    except Exception as e:return None,False,False,'invalid_json: '+str(e)[:150]
    good=isinstance(o,dict) and set(o)=={'segments'} and isinstance(o['segments'],list) and len(o['segments'])==int(stage[-1])
    if good:
        for i,segment in enumerate(o['segments'],1):
            if not isinstance(segment,dict) or set(segment)!={'index','emotion','evidence','confidence'} or type(segment['index']) is not int or segment['index']!=i:good=False;break
            if not validate(json.dumps({k:v for k,v in segment.items() if k!='index'}),'emotion')[2]:good=False;break
    return o,True,good,None if good else 'invalid_schema'
def qwen(model,paths,prompt,thinking):
    content=[]
    for path in paths:content.append({'type':'input_audio','input_audio':{'data':'data:audio/wav;base64,'+base64.b64encode(path.read_bytes()).decode(),'format':'wav'}})
    content.append({'type':'text','text':prompt})
    body={'model':model,'messages':[{'role':'user','content':content}],'modalities':['text'],'stream':True,'stream_options':{'include_usage':True}}
    if thinking:body.update(enable_thinking=True,reasoning_effort='medium')
    else:body.update(enable_thinking=False,temperature=0,max_tokens=1536)
    record={'raw_text':'','reasoning_content':'','events':[],'parameters':{k:v for k,v in body.items() if k!='messages'}}
    with requests.post('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',headers={'Authorization':'Bearer '+keys()['qwen']},json=body,stream=True,timeout=(20,300)) as r:
        record['http_status']=r.status_code
        if r.status_code!=200:record['error']=redact(r.text)[:4000];return record
        for line in r.iter_lines():
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':break
            e=json.loads(raw);record['events'].append(e)
            if e.get('error'):record['error']=redact(json.dumps(e['error']))
            if e.get('usage'):record['usage']=e['usage']
            if e.get('model'):record['returned_model']=e['model']
            for c in e.get('choices',[]):
                d=c.get('delta',{});record['raw_text']+=d.get('content') or '';record['reasoning_content']+=d.get('reasoning_content') or ''
                if c.get('finish_reason'):record['finish_reason']=c['finish_reason']
    return record
def step(paths,prompt,thinking=False,probe=False):
    model='stepaudio-3-realtime';ws=websocket.create_connection('wss://api.stepfun.com/v1/realtime?model='+model,header=['Authorization: Bearer '+keys()['step']],timeout=180)
    record={'raw_text':'','reasoning_content':'','events':[],'http_status':101,'returned_model':model}
    def send(kind,**fields):ws.send(json.dumps({'type':kind,**fields}))
    def receive():
        e=json.loads(ws.recv());record['events'].append(e)
        if e.get('type')=='error':raise RuntimeError(json.dumps(e,ensure_ascii=False))
        return e
    try:
        receive();session={'modalities':['text'],'instructions':prompt,'input_audio_format':'pcm16','turn_detection':None}
        if not thinking:session.update(temperature=.6,max_response_output_tokens=1536)
        if probe:session.update(enable_thinking=True,reasoning_effort='medium')
        record['parameters']=session;send('session.update',session=session)
        while True:
            e=receive()
            if e['type']=='session.updated':record['acknowledged_session']=e.get('session',{});break
        for path in paths:
            with wave.open(str(path),'rb') as w:sr=w.getframerate();channels=w.getnchannels();assert w.getsampwidth()==2;pcm=w.readframes(w.getnframes())
            x=np.frombuffer(pcm,dtype='<i2').astype(float).reshape(-1,channels).mean(axis=1)
            if sr!=24000:g=math.gcd(sr,24000);x=resample_poly(x,24000//g,sr//g)
            pcm=np.clip(np.rint(x),-32768,32767).astype('<i2').tobytes()
            for i in range(0,len(pcm),48000):send('input_audio_buffer.append',audio=base64.b64encode(pcm[i:i+48000]).decode())
            send('input_audio_buffer.commit')
            while receive()['type']!='input_audio_buffer.committed':pass
        send('response.create',response={'modalities':['text']});deadline=time.monotonic()+300
        while time.monotonic()<deadline:
            e=receive();kind=e['type']
            if kind in ['response.text.delta','response.audio_transcript.delta']:record['raw_text']+=e.get('delta','')
            if kind=='response.thinking.delta':record['reasoning_content']+=e.get('delta','')
            if kind=='response.done':
                response=e.get('response',{});record['usage']=response.get('usage',{});record['response_status']=response.get('status')
                if not record['raw_text']:
                    for item in response.get('output',[]):
                        for part in item.get('content',[]):record['raw_text']+=part.get('text',part.get('transcript',''))
                if response.get('status') not in ['completed',None]:record['error']=json.dumps(response.get('status_details',response))
                return record
        raise TimeoutError('response deadline')
    finally:ws.close()
def execute(model,stage,s,limiter):
    sid=s['sample_id'];path=OUT/'results'/model/stage/(sid+'.json')
    if path.exists():return
    paths,prompt=inputs(stage,s);attempt_dir=OUT/'attempts'/model/stage/sid;attempt_dir.mkdir(parents=True,exist_ok=True)
    start_attempt=len(list(attempt_dir.glob('*.json')))+1
    for number in range(start_attempt,start_attempt+5):
        limiter.wait();begin=time.monotonic();started=now()
        try:
            result=step(paths,prompt,thinking=stage=='thinking') if model.startswith('step') else qwen(model,paths,prompt,stage=='thinking')
            retry=result.get('http_status') in [408,429,500,502,503,504]
        except Exception as e:result={'raw_text':'','error':redact(str(e))[:3000]};retry=True
        parsed,jv,sv,error=check(result.get('raw_text',''),stage)
        record={'sample_id':sid,'model':model,'stage':stage,'started_at':started,'finished_at':now(),'latency_seconds':round(time.monotonic()-begin,4),'attempt_number':number,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'audio_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],'parsed':parsed,'json_valid':jv,'schema_valid':sv,**result}
        if error and not record.get('error'):record['error']=error
        if record.get('finish_reason')=='length':record['schema_valid']=False;record['error']='output_truncated'
        atomic(attempt_dir/f'{number:02d}.json',record)
        if retry and number<start_attempt+4:limiter.cooldown(min(120,20*2**(number-start_attempt)));continue
        atomic(path,record);print(json.dumps({'model':model,'stage':stage,'sample_id':sid,'valid':record['schema_valid'],'error':record.get('error','')[:100]},ensure_ascii=False),flush=True);return
def main():
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',default=MODELS);p.add_argument('--stages',nargs='+',default=STAGES);p.add_argument('--limit',type=int);p.add_argument('--wait-for-augmentation',action='store_true');args=p.parse_args()
    def model_run(model):
        if model=='qwen3.5-omni-flash' and args.wait_for_augmentation:
            while len(list((ROOT/'evaluation/augmentation/results'/model).rglob('*.json')))<3584:time.sleep(20)
            time.sleep(65)
        limiter=Limiter(1.2 if model=='qwen3.5-omni-flash' else .3)
        for stage in args.stages:
            if stage=='thinking' and model=='qwen3.5-omni-flash':continue
            rows=jobs(stage);random.Random(20261130).shuffle(rows)
            if args.limit:rows=rows[:args.limit]
            with cf.ThreadPoolExecutor(max_workers=4 if model=='qwen3.5-omni-flash' else 8) as pool:list(pool.map(lambda s:execute(model,stage,s,limiter),rows))
    with cf.ThreadPoolExecutor(max_workers=len(args.models)) as pool:list(pool.map(model_run,args.models))
if __name__=='__main__':main()
