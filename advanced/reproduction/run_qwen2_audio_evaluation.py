"""Run Qwen2-Audio on the fixed original 512 and unanimous 128 anonymous audios."""
import argparse,hashlib,json,os,random,time
from pathlib import Path
from run_moss_evaluation import ROOT,atomic,now,validate
MODEL='Qwen2-Audio-7B-Instruct'
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.cache/numba'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait-for-moss',action='store_true');args=parser.parse_args()
    if args.wait_for_moss:
        print('Queued: wait for MOSS original 512 and single-audio 128; Qwen weights not loaded.',flush=True)
        while (len(list((ROOT/'evaluation/results/MOSS-Audio-4B-Instruct').glob('*.json')))<512 or len(list((ROOT/'evaluation/advanced/results/MOSS-Audio-4B-Instruct/single').glob('*.json')))<128):time.sleep(20)
        time.sleep(5)
    import librosa,torch,transformers
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    assert torch.backends.mps.is_available(),'MPS unavailable'
    folder=ROOT/MODEL;device='mps';dtype=torch.float16
    index=json.loads((folder/'model.safetensors.index.json').read_text())
    assert all((folder/name).is_file() for name in set(index['weight_map'].values())),'Missing model shards'
    processor=AutoProcessor.from_pretrained(str(folder),local_files_only=True)
    print('Loading Qwen2-Audio-7B-Instruct on MPS FP16',flush=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,torch_dtype=dtype,device_map=device,attn_implementation='sdpa').eval()
    sr=processor.feature_extractor.sampling_rate
    protocol={'model':MODEL,'environment':'.venv-qwen-omni','torch':torch.__version__,'transformers':transformers.__version__,'device':device,'dtype':'float16','attn_implementation':'sdpa','do_sample':False,'max_new_tokens':1536,'use_cache':True,'checkpoint_generation_config':model.generation_config.to_dict(),'scope':{'original':512,'unanimous_single':128},'started_at':now()}
    atomic(ROOT/'evaluation/qwen2_audio_protocol.json',protocol)
    for stage in ['original','single']:
        base=ROOT/'evaluation' if stage=='original' else ROOT/'evaluation/advanced'
        rows=json.loads((base/'manifest.json').read_text());random.Random(20261130).shuffle(rows)
        prompt=(ROOT/'情绪识别提示词.txt').read_text() if stage=='original' else (base/'prompts/single.txt').read_text()
        for s in rows:
            path=base/'results'/MODEL/(s['sample_id']+'.json') if stage=='original' else base/'results'/MODEL/'single'/(s['sample_id']+'.json')
            if path.exists():continue
            begin=time.monotonic();started=now();audio_path=base/s['audio'];raw='';failure=None;tokens=0
            atomic(ROOT/'evaluation/qwen2_audio_inflight.json',{'sample_id':s['sample_id'],'stage':stage,'started_at':started})
            try:
                audio,_=librosa.load(audio_path,sr=sr,mono=True)
                conversation=[{'role':'user','content':[{'type':'audio','audio_url':'anonymous.wav'},{'type':'text','text':prompt}]}]
                text=processor.apply_chat_template(conversation,add_generation_prompt=True,tokenize=False)
                assert s['original_filename'] not in text and s['sample_id'] not in text
                inputs=processor(text=text,audio=[audio],sampling_rate=sr,return_tensors='pt',padding=True).to(device)
                inputs['input_features']=inputs['input_features'].to(dtype)
                with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=1536,do_sample=False,use_cache=True)
                generated=output[:,inputs['input_ids'].shape[1]:];tokens=generated.shape[1]
                raw=processor.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
                del output,generated,inputs
            except Exception as e:failure=type(e).__name__+': '+str(e)[:2000]
            parsed,jv,sv,error=validate(raw)
            if tokens>=1536:sv=False;error='output_truncated'
            r={'sample_id':s['sample_id'],'model':MODEL,'task':'emotion','stage':stage,'started_at':started,'finished_at':now(),'latency_seconds':round(time.monotonic()-begin,4),'attempt_number':1,'raw_text':raw,'parsed':parsed,'json_valid':jv,'schema_valid':sv,'error':failure or error,'usage':{'output_tokens':tokens},'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'audio_sha256':hashlib.sha256(audio_path.read_bytes()).hexdigest(),'parameters':{'device':'mps','dtype':'float16','do_sample':False,'max_new_tokens':1536,'use_cache':True}}
            if stage=='single':r['audio_sha256']=[r['audio_sha256']]
            atomic(path,r)
            if stage=='single':atomic(base/'attempts'/MODEL/'single'/s['sample_id']/'01.json',r)
            (ROOT/'evaluation/qwen2_audio_inflight.json').unlink(missing_ok=True)
            print(json.dumps({'sample_id':s['sample_id'],'stage':stage,'valid':sv,'seconds':r['latency_seconds'],'tokens':tokens,'error':r['error']},ensure_ascii=False),flush=True)
            if failure:raise RuntimeError(failure)
            torch.mps.empty_cache()
    atomic(ROOT/'evaluation/qwen2_audio_complete.json',{'completed_at':now(),'original':512,'unanimous_single':128})
if __name__=='__main__':main()
