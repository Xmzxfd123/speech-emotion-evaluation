"""Build frozen four-model evaluation handoff, review data, plots and JSONL."""
import collections,csv,hashlib,json,shutil,zipfile
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from export_evaluation import compute,LABELS
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'evaluation';OUT=ROOT/'deliverables/2026-11-28';WEB=ROOT/'github-pages/delivery'
MODELS=['qwen3.8-omni-flash','qwen3.5-omni-flash','stepaudio-3-realtime','MOSS-Audio-4B-Instruct']
ALIASES=['Qwen3.8 Omni','Qwen3.5 Omni','StepAudio 3','MOSS 4B']
def dump(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def jsonl(path,rows):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))
def csvwrite(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def main():
    OUT.mkdir(parents=True,exist_ok=True);WEB.mkdir(parents=True,exist_ok=True)
    selected=json.loads((SOURCE/'delivery/selection.json').read_text());original=json.loads((SOURCE/'manifest.json').read_text());datasets={'original512':original,**selected['sets']}
    records={m:{s['sample_id']:json.loads((SOURCE/'results'/m/(s['sample_id']+'.json')).read_text()) for s in original} for m in MODELS}
    assert all(len(rr)==512 for rr in records.values())
    summaries={};table=[];prediction_rows=[];sets_by_id={s['sample_id']:s['datasets'] for s in selected['union']}
    for dataset,rows in datasets.items():
        summaries[dataset]={};flat=[]
        for model in MODELS:
            rr=[records[model][s['sample_id']] for s in rows];m=compute(rows,rr);summaries[dataset][model]=m
            table.append({'dataset':dataset,'model':model,'sample_count':len(rows),'completed':m['completed'],'valid':m['valid'],'invalid':m['completed']-m['valid'],'correct':m['correct'],'accuracy':m['accuracy_completed'],'macro_precision':sum(v['precision'] for v in m['per_class'].values())/6,'macro_recall':sum(v['recall'] for v in m['per_class'].values())/6,'macro_f1':m['macro_f1_completed'],'json_valid_rate':m['json_valid_rate'],'schema_valid_rate':m['schema_valid_rate'],'latency_mean_seconds':m['latency_mean']})
            csvwrite(OUT/'confusion_matrices'/f'{dataset}__{model}.csv',[{'true_emotion':e,**m['confusion'][e]} for e in LABELS],['true_emotion',*LABELS,'invalid'])
            for s,r in zip(rows,rr):
                parsed=r.get('parsed');prediction=parsed.get('emotion') if isinstance(parsed,dict) else None
                flat.append({'dataset':dataset,'sample_id':s['sample_id'],'original_filename':s['original_filename'],'ground_truth':s['emotion'],'actor':s['actor'],'sentence':s['sentence'],'intensity':s['intensity'],'model':model,'prediction':prediction,'correct':bool(r['schema_valid'] and prediction==s['emotion']),'json_valid':r['json_valid'],'schema_valid':r['schema_valid'],'parsed':parsed,'raw_text':r.get('raw_text'),'error':r.get('error'),'latency_seconds':r['latency_seconds'],'started_at':r.get('started_at'),'finished_at':r.get('finished_at'),'prompt_sha256':r.get('prompt_sha256'),'audio_sha256':r.get('audio_sha256'),'parameters':r.get('parameters',{}),'usage':r.get('usage',{}),'review_datasets':sets_by_id.get(s['sample_id'],[])})
        jsonl(OUT/'predictions'/f'{dataset}.jsonl',flat)
        if dataset=='original512':prediction_rows=flat
    dump(OUT/'metrics_summary.json',summaries);csvwrite(OUT/'metrics_summary.csv',table,list(table[0]))
    dump(OUT/'selection/selection_protocol.json',selected['protocol'])
    for name in ['random120','majority120']:
        for ext in ['csv','json']:shutil.copyfile(SOURCE/'delivery'/f'{name}.{ext}',OUT/'selection'/f'{name}.{ext}')
    dump(OUT/'selection/unique206.json',selected['union'])
    captions=[];public_samples=[]
    for s in selected['union']:
        sid=s['sample_id'];cap=json.loads((SOURCE/'augmentation/captions'/(sid+'.json')).read_text());captions.append({'sample_id':sid,'datasets':s['datasets'],**{k:v for k,v in cap.items() if k!='events'}})
        pcm,sr=sf.read(SOURCE/s['audio'],dtype='int16');audio=OUT/'audio'/(sid+'.flac');audio.parent.mkdir(exist_ok=True)
        sf.write(audio,pcm,sr,subtype='PCM_16');assert np.array_equal(pcm,sf.read(audio,dtype='int16')[0])
        public_samples.append({**s,'audio':'audio/'+sid+'.flac','caption':cap.get('parsed'),'caption_schema_valid':cap['schema_valid'],'predictions':{m:{k:v for k,v in records[m][sid].items() if k not in ['events','parameters']} for m in MODELS}})
    jsonl(OUT/'predictions/captions_selected206.jsonl',captions)
    public={'created_at':datetime.now(timezone.utc).isoformat(),'protocol':selected['protocol'],'models':MODELS,'sets':{k:[s['sample_id'] for s in v] for k,v in selected['sets'].items()},'samples':public_samples,'metrics':summaries,'review_note':'Human scores start empty; no automatic score is represented as human evaluation.'}
    dump(OUT/'review_data.json',public)
    plots=OUT/'figures';plots.mkdir(exist_ok=True);colors=['#187c73','#d69c32','#5c75b7','#a55b80'];dataset_names=['Original 512','Random 120','Majority-match 120']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,metric,title in zip(axes,['accuracy_completed','macro_f1_completed'],['Accuracy (invalid outputs count as errors)','Macro-F1 (six classes)']):
        x=np.arange(3)
        for i,model in enumerate(MODELS):
            values=[summaries[d][model][metric] for d in datasets];bars=ax.bar(x+(i-1.5)*.19,values,.18,label=ALIASES[i],color=colors[i]);ax.bar_label(bars,labels=[f'{v:.1%}' for v in values],fontsize=7,padding=3)
        ax.set_xticks(x,dataset_names);ax.set_ylim(0,1);ax.set_title(title,fontsize=11);ax.set_ylabel('Score');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=4,frameon=False);fig.suptitle('Four-model emotion recognition | Original audio, no medium-thinking run',fontsize=13)
    for ext in ['png','svg','pdf']:fig.savefig(plots/f'four_model_comparison.{ext}',dpi=180)
    plt.close(fig)
    for dataset,title in zip(datasets,dataset_names):
        fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained');vmax=max(max(row.values()) for m in summaries[dataset].values() for row in m['confusion'].values())
        for ax,model,alias in zip(axes.flat,MODELS,ALIASES):
            matrix=np.array([[summaries[dataset][model]['confusion'][t][p] for p in LABELS+['invalid']] for t in LABELS]);assert matrix.sum()==len(datasets[dataset])
            ax.imshow(matrix,cmap='Blues',vmin=0,vmax=vmax);ax.set_xticks(range(7),LABELS+['invalid'],rotation=35,ha='right');ax.set_yticks(range(6),LABELS);ax.set_xlabel('Predicted');ax.set_ylabel('Dataset label');ax.set_title(alias)
            for y in range(6):
                for x in range(7):ax.text(x,y,str(matrix[y,x]),ha='center',va='center',color='white' if matrix[y,x]>vmax*.55 else '#152335',fontsize=9)
        fig.suptitle(title+' | Confusion counts (shared color scale)',fontsize=14)
        for ext in ['png','svg','pdf']:fig.savefig(plots/f'confusion_{dataset}.{ext}',dpi=170)
        plt.close(fig)
    code=OUT/'scripts';code.mkdir(exist_ok=True)
    for name in ['run_evaluation.py','run_moss_evaluation.py','run_qwen2_audio_evaluation.py','select_review_sets.py','build_delivery.py','export_evaluation.py','recompute_delivery_metrics.py']:
        p=ROOT/'scripts'/name
        if p.exists():shutil.copyfile(p,code/name)
    for name in ['情绪识别提示词.txt','声学线索标注提示词.txt','requirements-moss-audio.lock.txt','requirements-qwen-omni.lock.txt']:shutil.copyfile(ROOT/name,OUT/name)
    for name in ['manifest.json','models.json','sampling.json','protocol_notes.json','moss_protocol.json','qwen2_audio_protocol.json']:
        if (SOURCE/name).exists():dump(OUT/'provenance'/name,json.loads((SOURCE/name).read_text()))
    readme='''交付说明（2026-11-28）

主评测包含Qwen3.8 Omni、Qwen3.5 Omni、StepAudio 3、MOSS四个模型；Qwen2-Audio不纳入本次四模型对比。
数据：原始512条，以及从其中选择的随机120条和观众严格多数一致120条。严格多数是纯音频投票中目标标签票数>50%，不是全票一致。合格181条；一致集按类别尽量均衡后类内随机抽样，无补足样本。两组重叠34条，合计206条独立音频，不能当作240条独立样本。

selection/：筛选清单CSV/JSON、随机种子、类别分布、投票数和来源哈希。
predictions/：四模型逐条预测JSONL。original512为2048行，各120条子集各480行；captions_selected206为待核验音频的声学描述。
metrics_summary.csv/json：12行模型×数据集指标。CSV以UTF-8 BOM保存，便于Excel读取。
figures/：四模型对比图、每个集合的四模型混淆矩阵，提供PNG/SVG/PDF。
confusion_matrices/：12张原始计数矩阵CSV，行=数据集标签，列=预测，invalid单列。
audio/：206条实际原音频的无损FLAC，按匿名编号命名。
review.html/review.js/style.css与review_data.json：可离线启动的人工评分页。
scripts/：推理、样本选择、交付构建和指标复算代码。推理脚本保留项目目录布局约定和依赖，不含API密钥及模型权重。

无需模型、音频或联网即可复算指标：python3 scripts/recompute_delivery_metrics.py
离线查看评分页面：python3 -m http.server 8080，然后打开 http://localhost:8080/review.html
评分默认保存在当前浏览器。点击“绑定本地JSON文件”后，可持续保存到用户选择的文件（浏览器支持时）；也可导出JSON/CSV并在本机保存。评分不是自动生成，初始全部为空。多位核验者应使用不同核验者编号并分别导出，避免覆盖同一文件。

评测口径：严格要求JSON符合emotion/evidence/confidence三个字段；格式或调用失败在准确率分母中保留并计错。Macro-F1固定对六类平均；无预测或无支持的类别F1计0。子集指标从同一次原始预测中筛选，不重新调用模型。Qwen3.5曾因限流补测，主表使用最终返回，不能当作首次调用成功率。思考组、音频变换与旧128条实验未混入本包主指标。
输入匿名化：模型只收到音频与统一提示词；数据集标签、观众投票、原文件名不进入模型请求。Qwen API temperature=0；Step temperature=0.6并重采样为24kHz PCM16；MOSS MPS BF16贪心解码。配置差异与采样随机性限制严格因果比较。完整提示词、参数、时间、输入哈希保留在JSONL及provenance中。
声学质量与证据质量没有自动真值。页面提供音频清晰度、声学描述各维度质量和各模型证据质量人工评分；模型分类正确不等于声学证据真实。CREMA-D标签为表演目标，观众多数也不是客观心理真值。
数据来源：CREMA-D，Cao et al., 2014, DOI 10.1109/TAFFC.2014.2336244；https://github.com/CheyneyComputerScience/CREMA-D 。原数据集卡标注ODbL许可，副本附于provenance/CREMA-D-dataset-card.md；音频及原始数据遵循原数据许可。
'''
    (OUT/'README_交付说明.txt').write_text(readme);shutil.copyfile(ROOT/'data/crema-d/README.md',OUT/'provenance/CREMA-D-dataset-card.md')
    dump(OUT/'checks.json',{'original_rows':len(prediction_rows),'four_models_complete':True,'cohort_sizes':{k:len(v) for k,v in selected['sets'].items()},'majority_all_satisfy':all(s['strict_majority_match'] for s in selected['sets']['majority120']),'unique_audio_count':len(public_samples),'confusion_totals_verified':True,'audio_lossless_roundtrip_verified':True})
    shutil.copytree(OUT,WEB,dirs_exist_ok=True)
    print(json.dumps({'package':str(OUT),'metric_rows':len(table),'cohorts':selected['protocol'],'metrics':table},ensure_ascii=False))
if __name__=='__main__':main()
