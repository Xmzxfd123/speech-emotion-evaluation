"""Resumable, rate-limited perturbation and caption API jobs; no labels enter requests."""
import argparse,base64,concurrent.futures as cf,hashlib,json,os,random,threading,time
from pathlib import Path
import requests
from run_evaluation import ROOT,keys,redact,strict_json,validate,step_call,now

EXP=ROOT/'evaluation/augmentation'
MODELS=['qwen3.8-omni-flash','qwen3.5-omni-flash','stepaudio-3-realtime']
CONDITIONS=['control','volume_up','volume_down','tempo_up','tempo_down','pitch_up','pitch_down']
class Limiter:
    def __init__(self,interval):self.interval=interval;self.next=0.;self.lock=threading.Lock()
    def wait(self):
        with self.lock:
            time.sleep(max(0,self.next-time.monotonic()));self.next=time.monotonic()+self.interval
    def cooldown(self,seconds):
        with self.lock:self.next=max(self.next,time.monotonic()+seconds)

def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)

def qwen(model,audio,prompt,key,task):
    payload={'model':model,'messages':[{'role':'user','content':[
        {'type':'input_audio','input_audio':{'data':'data:audio/wav;base64,'+base64.b64encode(audio).decode(),'format':'wav'}},
        {'type':'text','text':prompt}]}],'modalities':['text'],'stream':True,'stream_options':{'include_usage':True},'max_tokens':4096 if task=='acoustic' else 1536,'temperature':0,'enable_thinking':False}
    if task=='acoustic':payload['response_format']={'type':'json_object'}
    events=[];text='';usage={};returned=None;finish=None
    with requests.post('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',json=payload,headers={'Authorization':'Bearer '+key},stream=True,timeout=(20,120)) as r:
        if r.status_code!=200:return {'http_status':r.status_code,'error':redact(r.text)[:4000],'raw_text':'','events':[],'retry_after':r.headers.get('Retry-After')}
        for line in r.iter_lines():
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':break
            e=json.loads(raw);events.append(e);returned=e.get('model',returned)
            if e.get('error'):return {'http_status':200,'error':redact(json.dumps(e['error'])),'raw_text':text,'events':events}
            if e.get('usage'):usage=e['usage']
            for c in e.get('choices',[]):text+=c.get('delta',{}).get('content') or '';finish=c.get('finish_reason') or finish
    return {'http_status':200,'raw_text':text,'events':events,'usage':usage,'returned_model':returned,'finish_reason':finish,'parameters':{k:v for k,v in payload.items() if k!='messages'}}

def execute(model,condition,sample,limiter,retry_failed=False,retry_invalid_caption=False):
    task='acoustic' if condition=='caption' else 'emotion';sid=sample['sample_id']
    folder=EXP/'captions' if task=='acoustic' else EXP/'results'/model/condition
    path=folder/(sid+'.json')
    if path.exists():
        previous=json.loads(path.read_text())
        if not ((retry_failed and previous.get('transport_failed')) or (task=='acoustic' and retry_invalid_caption and not previous['schema_valid'])):return
    prompt=(EXP/'prompts'/('acoustic.txt' if task=='acoustic' else 'emotion.txt')).read_text()
    audio_path=ROOT/'evaluation'/sample['audio'] if task=='acoustic' else EXP/'audio'/sample['variants'][condition]['wav']
    key=keys()['step' if model.startswith('step') else 'qwen']
    attempt_dir=EXP/'attempts'/model/condition/sid;attempt_dir.mkdir(parents=True,exist_ok=True)
    existing=list(attempt_dir.glob('*.json'));start_attempt=len(existing)+1
    for attempt in range(start_attempt,start_attempt+5):
        limiter.wait();started=now();begin=time.monotonic()
        inflight=EXP/'inflight'/model/condition/(sid+'.json');atomic(inflight,{'started_at':started,'attempt':attempt})
        try:
            result=step_call({'id':model},audio_path,prompt,key) if model.startswith('step') else qwen(model,audio_path.read_bytes(),prompt,key,task)
            transport_failed=result.get('http_status') in [408,429,500,502,503,504]
        except Exception as e:
            result={'raw_text':'','error':redact(str(e))[:4000],'events':[]};transport_failed=True
        parsed,jv,sv,err=validate(result.get('raw_text',''),task)
        record={'sample_id':sid,'model':model,'condition':condition,'task':task,'started_at':started,'finished_at':now(),'latency_seconds':round(time.monotonic()-begin,4),'attempt_number':attempt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'audio_sha256':hashlib.sha256(audio_path.read_bytes()).hexdigest(),'json_valid':jv,'schema_valid':sv,'parsed':parsed,'transport_failed':transport_failed,**result}
        if err and not record.get('error'):record['error']=err
        if record.get('finish_reason')=='length':record['schema_valid']=False;record['error']='output_truncated'
        atomic(attempt_dir/f'{attempt:02d}.json',record)
        inflight.unlink(missing_ok=True)
        if transport_failed and attempt<start_attempt+4:
            delay=min(120,20*2**(attempt-start_attempt))
            if result.get('http_status')==429:limiter.cooldown(delay)
            else:time.sleep(delay)
            continue
        atomic(path,record)
        print(json.dumps({'model':model,'condition':condition,'sample_id':sid,'valid':record['schema_valid'],'attempt':attempt,'error':record.get('error','')[:140]},ensure_ascii=False),flush=True)
        return

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['caption','emotion'],required=True);p.add_argument('--limit',type=int,default=512);p.add_argument('--retry-failed',action='store_true');p.add_argument('--retry-invalid-caption',action='store_true');p.add_argument('--conditions',nargs='*');args=p.parse_args()
    if args.mode=='caption':
        samples=json.loads((ROOT/'evaluation/manifest.json').read_text())[:args.limit];limiter=Limiter(.25)
        with cf.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda s:execute(MODELS[0],'caption',s,limiter,args.retry_failed,args.retry_invalid_caption),samples))
    else:
        samples=json.loads((EXP/'manifest.json').read_text())[:args.limit];rng=random.Random(20261129);rng.shuffle(samples)
        jobs=[]
        for s in samples:
            variants=CONDITIONS[1:].copy();rng.shuffle(variants)
            for c in ['control']+variants:
                if not args.conditions or c in args.conditions:jobs.append((c,s))
        def model_run(model):
            limiter=Limiter(1.08 if model=='qwen3.5-omni-flash' else .25)
            with cf.ThreadPoolExecutor(max_workers=4 if model=='qwen3.5-omni-flash' else 10) as pool:
                list(pool.map(lambda job:execute(model,*job,limiter,args.retry_failed),jobs))
        with cf.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(model_run,MODELS))
if __name__=='__main__':main()
