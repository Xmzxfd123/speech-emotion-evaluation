"""Export thinking and unanimous/reference/multi-part experiments with paired metrics."""
import collections,json,shutil,gzip
from pathlib import Path
from datetime import datetime,timezone
from run_augmentation import ROOT,atomic,MODELS
from export_evaluation import compute,LABELS
OUT=ROOT/'evaluation/advanced';PUBLIC=ROOT/'github-pages/advanced';ALL_MODELS=MODELS+['MOSS-Audio-4B-Instruct','Qwen2-Audio-7B-Instruct']
def read(p):return json.loads(p.read_text()) if p.exists() else None
def compact(r):return {k:v for k,v in r.items() if k not in ['events','acknowledged_session']} if r else None
def pair(rows,a,b):
    pairs=[(s,x,y) for s,x,y in zip(rows,a,b) if x and y and x['schema_valid'] and y['schema_valid']]
    return {'valid_pairs':len(pairs),'flips':sum(x['parsed']['emotion']!=y['parsed']['emotion'] for s,x,y in pairs),
        'before_correct':sum(x['parsed']['emotion']==s['emotion'] for s,x,y in pairs),'after_correct':sum(y['parsed']['emotion']==s['emotion'] for s,x,y in pairs),
        'wrong_to_correct':sum(x['parsed']['emotion']!=s['emotion'] and y['parsed']['emotion']==s['emotion'] for s,x,y in pairs),
        'correct_to_wrong':sum(x['parsed']['emotion']==s['emotion'] and y['parsed']['emotion']!=s['emotion'] for s,x,y in pairs)}
def multi_metrics(rows,rr):
    done=[(s,r) for s,r in zip(rows,rr) if r];valid=[(s,r) for s,r in done if r['schema_valid']];flat_rows=[];flat_records=[];exact=0;boundary_total=0;boundary_correct=0
    for s,r in done:
        predictions=r['parsed']['segments'] if r['schema_valid'] else None
        exact+=int(predictions is not None and all(p['emotion']==t['emotion'] for p,t in zip(predictions,s['segments'])))
        for i,t in enumerate(s['segments']):
            flat_rows.append({'emotion':t['emotion']})
            flat_records.append({**r,'parsed':predictions[i] if predictions else None})
        if predictions:
            for i in range(1,len(predictions)):
                boundary_total+=1;boundary_correct+=int((predictions[i]['emotion']!=predictions[i-1]['emotion'])==(s['segments'][i]['emotion']!=s['segments'][i-1]['emotion']))
    segment=compute(flat_rows,flat_records) if flat_rows else None
    return {'completed':len(done),'valid':len(valid),'pending':len(rows)-len(done),'exact_correct':exact,'exact_accuracy':exact/len(done) if done else None,
        'segments':segment,'change_detection_valid_boundaries':boundary_total,'change_detection_correct':boundary_correct,
        'error_counts':dict(collections.Counter(r.get('error','invalid').split(':')[0] for s,r in done if not r['schema_valid']))}
def export():
    rows=read(OUT/'manifest.json');mixtures=read(OUT/'mixtures.json');original=read(ROOT/'evaluation/manifest.json')
    summary={'updated_at':datetime.now(timezone.utc).isoformat(),'expected':1695,'protocol':read(OUT/'protocol.json'),'capabilities':read(OUT/'capabilities.json'),'models':{}}
    atomic(PUBLIC/'manifest.json',rows);atomic(PUBLIC/'mixtures.json',mixtures);atomic(PUBLIC/'original_manifest.json',original)
    total=0
    for model in ALL_MODELS:
        metrics={};baseline=[read(OUT/'results'/model/'single'/(s['sample_id']+'.json')) for s in rows]
        for stage in (['single'] if model not in MODELS else ['single','reference','multi2','multi3'])+(['thinking'] if model==MODELS[0] else []):
            samples=original if stage=='thinking' else ([s for s in mixtures if s['part_count']==int(stage[-1])] if stage.startswith('multi') else rows)
            rr=[read(OUT/'results'/model/stage/(s['sample_id']+'.json')) for s in samples]
            m=multi_metrics(samples,rr) if stage.startswith('multi') else compute(samples,rr)
            if stage=='reference':m['paired']=pair(rows,baseline,rr)
            if stage=='thinking':
                previous=[read(ROOT/'evaluation/results'/model/(s['sample_id']+'.json')) for s in samples]
                m['paired_with_previous']=pair(samples,previous,rr);m['reasoning_observed']=sum(bool(r and r.get('reasoning_content')) for r in rr)
                m['comparison_note']='Thinking enabled with medium effort; other sampling/length parameters use provider defaults. Previous run fixed temperature=0 and max_tokens=1536, so this is not an isolated thinking-only intervention.'
            metrics[stage]=m;total+=m['completed']
            atomic(PUBLIC/'results'/model/(stage+'.json'),{s['sample_id']:compact(r) for s,r in zip(samples,rr) if r})
        summary['models'][model]=metrics
    summary['completed']=total;summary['complete']=total==summary['expected'];atomic(PUBLIC/'summary.json',summary);atomic(OUT/'summary.json',summary)
    shutil.copytree(OUT/'prompts',PUBLIC/'prompts',dirs_exist_ok=True);shutil.copyfile(OUT/'capabilities.json',PUBLIC/'capabilities.json')
    reproduce=PUBLIC/'reproduction';reproduce.mkdir(exist_ok=True)
    for name in ['prepare_advanced.py','advanced_api.py','run_moss_advanced.py','run_qwen2_audio_evaluation.py','export_advanced.py']:shutil.copyfile(ROOT/'scripts'/name,reproduce/name)
    shutil.copyfile(ROOT/'requirements-qwen-omni.lock.txt',reproduce/'requirements-qwen-omni.lock.txt')
    if (ROOT/'evaluation/qwen2_audio_protocol.json').exists():shutil.copyfile(ROOT/'evaluation/qwen2_audio_protocol.json',PUBLIC/'qwen2_audio_protocol.json')
    if (ROOT/'evaluation/qwen2_audio_artifact_hashes.json').exists():shutil.copyfile(ROOT/'evaluation/qwen2_audio_artifact_hashes.json',reproduce/'qwen2_audio_artifact_hashes.json')
    atomic(PUBLIC/'audience_votes_selected.json',{s['sample_id']:{'filename':s['original_filename'],'target':s['audience'],'reference_filename':s['reference']['original_filename'],'reference':s['reference']['audience']} for s in rows})
    lines=['中等思考、一致样本、中性参考与多情绪评测','公开快照：'+summary['updated_at'],f'完成 {total}/1695 条；其中Qwen3.8思考512条，三个API各309条，MOSS及Qwen2-Audio各仅128条单音频。MOSS原始512条结果另见主评测页；用户已取消Qwen2-Audio原始512条评测。','',
        '思考设置：仅Qwen3.8，enable_thinking=true、reasoning_effort=medium，其余生成参数不传，使用服务端默认。Qwen3.5官方不支持思考；StepAudio中等强度无法确认，用户明确要求跳过其思考组。与历史非思考结果比较同时改变了其他参数设置，不能把差异只归因于思考。',
        '第2项按用户要求沿用旧非思考配置：Qwen temperature=0、enable_thinking=false、max_tokens=1536；Step沿用旧接口参数 temperature=0.6、max_response_output_tokens=1536（未确认独立思考开关）；MOSS本地MPS BF16贪心解码，max_new_tokens=1536。',
        '筛选：从全7442条中，按官方tabulatedVotes.csv的queryType=1纯音频评分筛出所有投票者均投数据集目标类别的274条；再选择128条，六类数量为anger40/disgust2/fear23/happy17/neutral40/sad6，覆盖86位说话人、12句台词。稀有类别样本极少，宏平均F1也受个别样本显著影响。',
        '参考：仅三个API参与。同一说话人、独立中性音频、排除128个待测文件。优先观众一致，其次中性严格多数，再优先同一句台词。第一条为参考，第二条为目标；模型只预测目标。Qwen API在同一输入中包含两条独立音频，Step在同一会话中先后提交两条音频并只在二者提交后生成一次。MOSS和本地Qwen2-Audio不参与参考及拼接实验。',
        '拼接：31条双片段+22条三片段，128条源音频在两个集合合计各出现一次。固定随机顺序，片段间插入0.35秒静音，不调节增益。提示词给定片段数，不提供情绪、演员信息、文件名或具体时间边界；相邻相同情绪也须分段输出。因此测试的是已知片段数下的有序情绪识别，不是无约束的情绪边界检测。',
        '统计：单音频分母为已完成数，格式/调用失败计错。参考改善只在两组均有效的配对中计算，并同时报告各组全部完成结果。多片段既报告整条序列全部正确率，也报告原片段级准确率/Macro-F1；结构无效的整条音频所有片段均计错。',
        '局限：一致样本偏向清晰表演，不能推广为全数据集性能；观众一致也不等于客观真值；中性参考增加输入长度和上下文，收益不能完全归因于说话人校准；拼接中可能换说话人及台词，且没有新的人类整体标注；格式有效、分类正确都不能证明声学证据真实。','']
    for model,mm in summary['models'].items():
        lines.append(model)
        for stage,m in mm.items():
            lines.append(f"  {stage}: 完成{m['completed']}，有效{m['valid']}")
            if stage.startswith('multi'):
                if m['completed']:lines.append(f"    整序列准确率 {m['exact_accuracy']:.2%}；片段准确率 {m['segments']['accuracy_completed']:.2%}；片段Macro-F1 {m['segments']['macro_f1_completed']:.4f}")
            elif m['completed']:lines.append(f"    准确率 {m['accuracy_completed']:.2%}；Macro-F1 {m['macro_f1_completed']:.4f}；预测分布 {json.dumps(m['prediction_counts'],ensure_ascii=False)}")
            if stage=='reference':lines.append('    与无参考配对：'+json.dumps(m['paired'],ensure_ascii=False))
            if stage=='thinking':lines.append('    与历史非思考配对：'+json.dumps(m['paired_with_previous'],ensure_ascii=False))
            if m['error_counts']:lines.append('    错误：'+json.dumps(m['error_counts'],ensure_ascii=False))
    (PUBLIC/'report.txt').write_text('\n'.join(lines)+'\n');shutil.copyfile(PUBLIC/'report.txt',OUT/'测试结果与模型局限.txt')
    if summary['complete']:
        archives=PUBLIC/'raw_attempts';archives.mkdir(exist_ok=True)
        for model in ALL_MODELS:
            with gzip.open(archives/(model+'.jsonl.gz'),'wt',encoding='utf-8') as f:
                for p in sorted((OUT/'attempts'/model).rglob('*.json')):f.write(json.dumps(read(p),ensure_ascii=False)+'\n')
    print(json.dumps({'advanced_completed':total,'expected':summary['expected']}),flush=True);return summary
if __name__=='__main__':export()
