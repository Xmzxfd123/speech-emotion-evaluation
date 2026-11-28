"""Publish partial or complete paired results without treating inherited labels as truth."""
import collections,csv,json,shutil,gzip
from datetime import datetime,timezone
from pathlib import Path
from run_augmentation import EXP,ROOT,MODELS,CONDITIONS,atomic
from export_evaluation import compute,LABELS,export as export_original
PUBLIC=ROOT/'github-pages/augmentation'
def read(path):return json.loads(path.read_text()) if path.exists() else None
def compact(r):return {k:v for k,v in r.items() if k not in ['events']} if r else None
def export():
    rows=read(EXP/'manifest.json');summary={'updated_at':datetime.now(timezone.utc).isoformat(),'expected_emotion':10752,'expected_captions':512,'models':{},'protocol':read(EXP/'protocol.json')}
    atomic(PUBLIC/'manifest.json',rows)
    flat=[]
    for model in MODELS:
        metrics={};controls=[read(EXP/'results'/model/'control'/(s['sample_id']+'.json')) for s in rows]
        for c in CONDITIONS:
            rr=[read(EXP/'results'/model/c/(s['sample_id']+'.json')) for s in rows];m=compute(rows,rr)
            paired=[(s,a,b) for s,a,b in zip(rows,controls,rr) if a and b and a['schema_valid'] and b['schema_valid']]
            flips=[(s,a,b) for s,a,b in paired if a['parsed']['emotion']!=b['parsed']['emotion']]
            transitions=collections.Counter(a['parsed']['emotion']+' → '+b['parsed']['emotion'] for _,a,b in flips)
            m['paired']={'valid_pairs':len(paired),'flips':len(flips),'flip_rate':len(flips)/len(paired) if paired else None,
                'inherited_label_accuracy_delta':sum(int(b['parsed']['emotion']==s['emotion'])-int(a['parsed']['emotion']==s['emotion']) for s,a,b in paired)/len(paired) if paired else None,
                'correct_to_wrong':sum(a['parsed']['emotion']==s['emotion'] and b['parsed']['emotion']!=s['emotion'] for s,a,b in paired),
                'wrong_to_correct':sum(a['parsed']['emotion']!=s['emotion'] and b['parsed']['emotion']==s['emotion'] for s,a,b in paired),
                'transitions':dict(transitions),'examples':[s['sample_id'] for s,_,_ in flips[:12]]}
            metrics[c]=m
            atomic(PUBLIC/'results'/model/(c+'.json'),{s['sample_id']:compact(r) for s,r in zip(rows,rr) if r})
            for s,r in zip(rows,rr):
                if r:flat.append({'sample_id':s['sample_id'],'source_emotion':s['emotion'],'model':model,'condition':c,'prediction':r['parsed'].get('emotion') if isinstance(r.get('parsed'),dict) else None,'schema_valid':r['schema_valid'],'error':r.get('error'),'latency_seconds':r['latency_seconds'],'raw_text':r['raw_text']})
        summary['models'][model]=metrics
    captions={s['sample_id']:compact(r) for s in rows if (r:=read(EXP/'captions'/(s['sample_id']+'.json')))}
    summary['captions']={'completed':len(captions),'valid':sum(r['schema_valid'] for r in captions.values()),'errors':dict(collections.Counter(r.get('error') or 'none' for r in captions.values() if not r['schema_valid']))}
    valid_captions=[r['parsed'] for r in captions.values() if r['schema_valid']]
    summary['captions']['distributions']={dimension:dict(collections.Counter(p[dimension][field] for p in valid_captions)) for dimension,field in [('pitch','level'),('loudness','level'),('speaking_rate','level'),('pauses','presence'),('rhythm_stress','rhythm'),('voice_quality','assessment')]}
    summary['captions']['status_counts']=dict(collections.Counter(p['status'] for p in valid_captions))
    caption_first=[read(EXP/'attempts'/MODELS[0]/'caption'/s['sample_id']/'01.json') for s in rows]
    summary['captions']['first_attempt_valid']=sum(bool(r and r['schema_valid']) for r in caption_first)
    first_failures={r['sample_id']:compact(r) for r in caption_first if r and not r['schema_valid']}
    atomic(PUBLIC/'caption_first_failures.json',first_failures)
    summary['captions']['first_attempt_errors']=dict(collections.Counter(r.get('error','unknown') for r in first_failures.values()))
    summary['captions']['retry_note']='Only structurally invalid captions are requested again with the identical prompt. First outputs are retained. Emotion schema errors are not retried.'
    atomic(PUBLIC/'captions.json',captions)
    summary['completed_emotion']=sum(m['completed'] for mm in summary['models'].values() for m in mm.values())
    summary['attempts']={}
    for model in MODELS:
        paths=list((EXP/'attempts'/model).rglob('*.json'));errors=collections.Counter();usage=collections.Counter();first_valid=0
        for p in paths:
            r=read(p)
            if r.get('error'):errors['http_'+str(r['http_status']) if r.get('http_status') not in [None,200,101] else r['error'].split(':')[0]]+=1
            if p.stem=='01' and r['schema_valid']:first_valid+=1
            for k,v in (r.get('usage') or {}).items():
                if type(v) in [int,float]:usage[k]+=v
        summary['attempts'][model]={'recorded_requests':len(paths),'first_attempt_valid':first_valid,'error_counts':dict(errors),'usage':dict(usage),'note':'Qwen3.8 includes caption attempts; usage is not an invoiced monetary cost.'}
    moss=[read(ROOT/'evaluation/results/MOSS-Audio-4B-Instruct'/(s['sample_id']+'.json')) for s in rows]
    summary['moss']=compute(rows,moss)
    evidence_counts=collections.Counter(r['parsed']['evidence'] for r in moss if r and r['schema_valid'])
    summary['moss']['repeated_evidence']=[{'evidence':e,'count':n} for e,n in evidence_counts.most_common(10) if n>1]
    summary['moss']['by_intensity']={i:compute([s for s in rows if s['intensity']==i],[r for s,r in zip(rows,moss) if s['intensity']==i]) for i in ['LO','MD','HI','XX']}
    atomic(PUBLIC/'moss.json',{s['sample_id']:compact(r) for s,r in zip(rows,moss) if r})
    atomic(PUBLIC/'summary.json',summary);atomic(EXP/'summary.json',summary)
    with (PUBLIC/'predictions.csv').open('w',newline='') as f:
        fields=['sample_id','source_emotion','model','condition','prediction','schema_valid','error','latency_seconds','raw_text'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    for name in ['acoustic','emotion']:
        shutil.copyfile(EXP/'prompts'/(name+'.txt'),PUBLIC/(name+'_prompt.txt'))
    shutil.copyfile(ROOT/'evaluation/acoustic_schema.json',PUBLIC/'acoustic_schema.json')
    code=PUBLIC/'reproduction';code.mkdir(exist_ok=True)
    for name in ['prepare_augmentation.py','run_augmentation.py','run_evaluation.py','run_moss_evaluation.py','export_augmentation.py','export_evaluation.py','verify_experiment.py']:
        shutil.copyfile(ROOT/'scripts'/name,code/name)
    if (ROOT/'evaluation/moss_protocol.json').exists():shutil.copyfile(ROOT/'evaluation/moss_protocol.json',PUBLIC/'moss_protocol.json')
    if (ROOT/'evaluation/moss_artifact_hashes.json').exists():shutil.copyfile(ROOT/'evaluation/moss_artifact_hashes.json',code/'moss_artifact_hashes.json')
    for name in ['requirements-moss-audio.txt','requirements-moss-audio.lock.txt']:
        shutil.copyfile(ROOT/name,code/name)
    (code/'README.txt').write_text('复现目录布局：将脚本放在项目 scripts/ 下；原始匿名512条WAV及manifest.json放在 evaluation/ 下；acoustic_schema.json也放在 evaluation/。将两个提示词按 acoustic.txt / emotion.txt 放在 evaluation/augmentation/prompts/。为脚本配置本机Rubber Band路径，安装numpy、soundfile、requests、websocket-client、scipy、jsonschema。api-key.txt 仅存放本机且不要提交，使用 qwen: 与 step: 两行提供密钥。先运行 prepare_augmentation.py，再同时运行 run_augmentation.py --mode emotion 和 --mode caption。MOSS 使用独立环境、官方固定源码与本地权重，见 moss_protocol.json；通过 run_moss_evaluation.py 运行。export_augmentation.py还依赖原评测的models/sampling/protocol等清单。导出的原始返回保留JSON格式错误，不能将自动提取或修补后的内容当成原始有效输出。\n')
    if summary['completed_emotion']==10752 and len(captions)==512 and summary['moss']['completed']==512:
        archives=PUBLIC/'raw_attempts';archives.mkdir(exist_ok=True)
        for model in MODELS:
            with gzip.open(archives/(model+'.jsonl.gz'),'wt',encoding='utf-8') as f:
                for p in sorted((EXP/'attempts'/model).rglob('*.json')):f.write(json.dumps(read(p),ensure_ascii=False)+'\n')
    original=export_original()
    original['samples']=[{**s,'audio':'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/'+s['original_filename']} for s in original['samples']]
    original['review_note']='证据待人工核听；新 Qwen3.8 声学描述与变换结果见 experiment.html。'
    original['protocol']['moss']=read(ROOT/'evaluation/moss_protocol.json')
    atomic(ROOT/'github-pages/results.json',original)
    lines=['音频单因素变换与声学描述评测','快照时间：'+summary['updated_at'],f"情绪结果：{summary['completed_emotion']}/10752；原始声学描述：{len(captions)}/512；本地 MOSS：{summary['moss']['completed']}/512",'',
        '设计：同一批512条匿名原始音频，七个条件。控制组统一-6dB；音量±3dB均相对控制组。变速0.85/1.15保持音高；变调±2半音保持时长并尝试保持共振峰。变速、变调先匹配原波形RMS，再施加控制组共同增益。使用Rubber Band 4.0.0 R3；完整参数与合成信号测试见summary.json/protocol。',
        '统计：完成数包括失败；继承标签一致率分母为已完成数，格式/调用失败算不一致。Macro-F1对六类平均。翻转率仅在控制组与变换组均严格有效的配对上计算，并报告有效配对数。各模型各条件尚未完成时不直接比较阶段排名。',
        '解释边界：变换可能真的改变听者感知的情绪，因此原标签只作为继承标签，不是变换后人工复核真值。对照组只有一次生成，阶跃temperature=0.6；API漂移、采样随机性和算法伪影均可能造成变化，不能把所有翻转归因于声学因素。RMS相同不保证感知响度相同；共振峰保持不是完全保真。',
        '声学描述：Qwen3.8对未修改的原始音频使用用户原文提示词。首次512条中506条结构有效；仅对6条结构错误以相同提示词补测，首次返回保留在attempts归档中。最新结构有效数不能替代首次成功率。音高、响度、语速等描述不是仪器测量或人工真值，仍需核听。情绪任务不按格式或预测对错补测；仅网络/限流失败重试。MOSS只测试原始512条音频，使用相同情绪提示词、本地MPS BF16贪心解码。','']
    for model,mm in summary['models'].items():
        lines.append(model)
        for c,m in mm.items():
            rate=m['accuracy_completed'];flip=m['paired']['flip_rate']
            lines.append(f"  {c}: 完成{m['completed']}/512，有效{m['valid']}，继承标签一致率{rate:.2%}" if rate is not None else f'  {c}: 尚无结果')
            if flip is not None:lines.append(f"    相对控制组翻转{m['paired']['flips']}/{m['paired']['valid_pairs']} ({flip:.2%}); 转移{json.dumps(m['paired']['transitions'],ensure_ascii=False)}")
            if m['error_counts']:lines.append('    错误：'+json.dumps(m['error_counts'],ensure_ascii=False))
        control=mm['control']
        if control['valid']:
            dominant=max(control['prediction_counts'],key=control['prediction_counts'].get)
            lines.append(f"  控制组最常预测 {dominant}：{control['prediction_counts'][dominant]}/{control['valid']}；类别召回见summary.json，不能只看总体一致率。")
        historical=original['summaries'][model]
        lines.append(f"  历史未变换原音频准确率 {historical['accuracy_completed']:.2%}。控制组施加-6dB且在新时段重新调用，差值混合了增益、模型版本/时间与随机性影响。")
    lines.extend(['','声学描述结构错误：'+json.dumps(summary['captions'],ensure_ascii=False),'',
        '本地 MOSS：'+json.dumps({k:v for k,v in summary['moss'].items() if k in ['completed','valid','correct','accuracy_completed','macro_f1_completed','prediction_counts','per_class','error_counts','latency_mean','repeated_evidence']},ensure_ascii=False),
        'MOSS 的单次本地贪心解码结果不能代表其他硬件、量化、提示词或采样设置。长篇笼统声学依据是否吻合，需要人工逐条核听；分类标签正确不能证明依据正确。',
        '尝试与用量：'+json.dumps(summary['attempts'],ensure_ascii=False)])
    (PUBLIC/'report.txt').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(PUBLIC/'report.txt',EXP/'测试结果与模型局限.txt')
    print(json.dumps({'emotion':summary['completed_emotion'],'caption':len(captions),'moss':summary['moss']['completed']}),flush=True)
    return summary
if __name__=='__main__':export()
