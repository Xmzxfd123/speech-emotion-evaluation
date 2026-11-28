"""Resume the fixed anonymous 512-audio emotion evaluation on local MOSS."""
import argparse,hashlib,json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/MOSS-Audio'))
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
MODEL='MOSS-Audio-4B-Instruct'
def now():return datetime.now(timezone.utc).isoformat()
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)
def validate(raw):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate_key')
            d[k]=v
        return d
    try:o=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite')))
    except Exception as e:return None,False,False,'invalid_json: '+str(e)[:150]
    valid=isinstance(o,dict) and set(o)=={'emotion','evidence','confidence'} and o['emotion'] in ['anger','disgust','fear','happy','neutral','sad'] and isinstance(o['evidence'],str) and bool(o['evidence'].strip()) and type(o['confidence']) in (int,float) and 0<=o['confidence']<=1
    return o,True,valid,None if valid else 'invalid_schema'
def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=512);args=p.parse_args()
    import torch
    from src.audio_io import load_audio
    from src.configuration_moss_audio import MossAudioConfig
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor
    assert torch.backends.mps.is_available(),'MPS unavailable'
    folder=ROOT/MODEL;dtype=torch.bfloat16;device='mps'
    config=MossAudioConfig.from_pretrained(str(folder),local_files_only=True)
    processor=MossAudioProcessor.from_pretrained(str(folder),local_files_only=True,trust_remote_code=True,enable_time_marker=True)
    print('Loading local MOSS weights on MPS BF16',flush=True)
    model=MossAudioModel.from_pretrained(str(folder),config=config,dtype=dtype,device_map=device,local_files_only=True,attn_implementation='sdpa').eval()
    prompt=(ROOT/'情绪识别提示词.txt').read_text();samples=json.loads((ROOT/'evaluation/manifest.json').read_text())[:args.limit]
    atomic(ROOT/'evaluation/moss_protocol.json',{'model':MODEL,'device':device,'dtype':'bfloat16','do_sample':False,'max_new_tokens':1536,'use_cache':True,'attn_implementation':'sdpa','prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'source_commit':'66326e6e0db34f036c86a76ba005efa4830c69dd','torch':torch.__version__,'started_at':now(),'scope':'512 original anonymous audio files; emotion task with identical user prompt'})
    for s in samples:
        path=ROOT/'evaluation/results'/MODEL/(s['sample_id']+'.json')
        if path.exists():continue
        begin=time.monotonic();started=now();raw='';error=None;tokens=0
        atomic(ROOT/'evaluation/moss_inflight.json',{'sample_id':s['sample_id'],'started_at':started})
        try:
            audio=load_audio(str(ROOT/'evaluation'/s['audio']),sample_rate=processor.config.mel_sr)
            inputs=processor(text=prompt,audios=[audio],return_tensors='pt').to(device)
            inputs['audio_data']=inputs['audio_data'].to(dtype)
            inputs['audio_input_mask']=inputs['input_ids']==processor.audio_token_id
            with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=1536,do_sample=False,use_cache=True)
            generated=output[0,inputs['input_ids'].shape[1]:];tokens=len(generated)
            raw=processor.decode(generated,skip_special_tokens=True)
            del output,generated,inputs
        except Exception as e:error=type(e).__name__+': '+str(e)[:2000]
        parsed,jv,sv,err=validate(raw)
        if tokens>=1536:sv=False;err='output_truncated'
        record={'sample_id':s['sample_id'],'model':MODEL,'task':'emotion','started_at':started,'finished_at':now(),'latency_seconds':round(time.monotonic()-begin,4),'raw_text':raw,'parsed':parsed,'json_valid':jv,'schema_valid':sv,'error':error or err,'usage':{'output_tokens':tokens},'audio_sha256':s['sha256'],'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'parameters':{'do_sample':False,'max_new_tokens':1536,'dtype':'bfloat16','device':'mps'}}
        atomic(path,record);(ROOT/'evaluation/moss_inflight.json').unlink(missing_ok=True)
        print(json.dumps({'sample_id':s['sample_id'],'valid':sv,'seconds':record['latency_seconds'],'tokens':tokens,'error':record['error']},ensure_ascii=False),flush=True)
        if error:raise RuntimeError(error)
        torch.mps.empty_cache()
if __name__=='__main__':main()
