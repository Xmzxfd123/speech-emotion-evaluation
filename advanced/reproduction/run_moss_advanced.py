"""Queue local MOSS after the original evaluation, retaining one GPU model at a time."""
import argparse,hashlib,json,os,random,sys,time
from pathlib import Path
from run_moss_evaluation import ROOT,MODEL,atomic,now,validate
OUT=ROOT/'evaluation/advanced'
def check(raw,stage):
    if not stage.startswith('multi'):return validate(raw)
    # The outer and each inner object are parsed with duplicate/nonfinite rejection.
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate_key')
            d[k]=v
        return d
    try:o=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite')))
    except Exception as e:return None,False,False,'invalid_json: '+str(e)[:150]
    good=isinstance(o,dict) and set(o)=={'segments'} and isinstance(o['segments'],list) and len(o['segments'])==int(stage[-1])
    if good:
        for i,s in enumerate(o['segments'],1):
            if not isinstance(s,dict) or set(s)!={'index','emotion','evidence','confidence'} or type(s['index']) is not int or s['index']!=i:good=False;break
            if not validate(json.dumps({k:v for k,v in s.items() if k!='index'}))[2]:good=False;break
    return o,True,good,None if good else 'invalid_schema'
def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-for-original',action='store_true');args=p.parse_args()
    if args.wait_for_original:
        print('Waiting for original 512 MOSS results; GPU model not loaded yet.',flush=True)
        while len(list((ROOT/'evaluation/results'/MODEL).glob('*.json')))<512:time.sleep(20)
        time.sleep(5)
    import torch
    from src.audio_io import load_audio
    from src.configuration_moss_audio import MossAudioConfig
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor
    assert torch.backends.mps.is_available();device='mps';dtype=torch.bfloat16;folder=ROOT/MODEL
    processor=MossAudioProcessor.from_pretrained(str(folder),local_files_only=True,trust_remote_code=True,enable_time_marker=True)
    config=MossAudioConfig.from_pretrained(str(folder),local_files_only=True)
    print('Loading MOSS for 128 unanimous single-audio targets only',flush=True)
    model=MossAudioModel.from_pretrained(str(folder),config=config,dtype=dtype,device_map=device,local_files_only=True,attn_implementation='sdpa').eval()
    # User narrowed MOSS scope: only the 128 single-audio targets after original 512.
    for stage in ['single']:
        rows=json.loads((OUT/('mixtures.json' if stage.startswith('multi') else 'manifest.json')).read_text())
        if stage.startswith('multi'):rows=[s for s in rows if s['part_count']==int(stage[-1])]
        random.Random(20261130).shuffle(rows);prompt=(OUT/'prompts'/(stage+'.txt')).read_text()
        for s in rows:
            sid=s['sample_id'];path=OUT/'results'/MODEL/stage/(sid+'.json')
            if path.exists():continue
            paths=[OUT/s['reference']['audio'],OUT/s['audio']] if stage=='reference' else [OUT/s['audio']]
            begin=time.monotonic();started=now();raw='';failure=None;tokens=0
            atomic(OUT/'moss_inflight.json',{'sample_id':sid,'stage':stage,'started_at':started})
            try:
                audios=[load_audio(str(p),sample_rate=processor.config.mel_sr) for p in paths]
                text=prompt
                if len(paths)==2:
                    span='<|audio_bos|><|AUDIO|><|audio_eos|>'
                    text=processor._build_default_prompt(prompt,has_audio=True).replace(span,span+'\n'+span,1)
                inputs=processor(text=text,audios=audios,return_tensors='pt').to(device)
                inputs['audio_data']=inputs['audio_data'].to(dtype);inputs['audio_input_mask']=inputs['input_ids']==processor.audio_token_id
                with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=1536,do_sample=False,use_cache=True)
                generated=output[0,inputs['input_ids'].shape[1]:];tokens=len(generated);raw=processor.decode(generated,skip_special_tokens=True)
                del inputs,output,generated
            except Exception as e:failure=type(e).__name__+': '+str(e)[:2000]
            parsed,jv,sv,error=check(raw,stage)
            if tokens>=1536:sv=False;error='output_truncated'
            r={'sample_id':sid,'model':MODEL,'stage':stage,'started_at':started,'finished_at':now(),'latency_seconds':round(time.monotonic()-begin,4),'attempt_number':1,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'audio_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],'parsed':parsed,'json_valid':jv,'schema_valid':sv,'raw_text':raw,'error':failure or error,'usage':{'output_tokens':tokens},'parameters':{'device':'mps','dtype':'bfloat16','do_sample':False,'max_new_tokens':1536,'audio_count':len(paths)}}
            atomic(path,r);atomic(OUT/'attempts'/MODEL/stage/sid/'01.json',r);(OUT/'moss_inflight.json').unlink(missing_ok=True)
            print(json.dumps({'sample_id':sid,'stage':stage,'valid':sv,'seconds':r['latency_seconds'],'error':r['error']},ensure_ascii=False),flush=True)
            if failure:raise RuntimeError(failure)
            torch.mps.empty_cache()
if __name__=='__main__':main()
