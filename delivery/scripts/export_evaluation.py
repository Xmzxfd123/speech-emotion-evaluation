"""Export partial/final metrics without removing failed samples."""
import collections,csv,json,statistics,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'evaluation';PUBLIC=ROOT/'speech-eval-site/dist'
LABELS=['anger','disgust','fear','happy','neutral','sad']
def compute(rows,records):
    done=[r for r in records if r];valid=[r for r in done if r['schema_valid']]
    matrix={e:{p:0 for p in LABELS+['invalid']} for e in LABELS};correct=0
    for s,r in zip(rows,records):
        if not r:continue
        p=r['parsed']['emotion'] if r['schema_valid'] else 'invalid'
        matrix[s['emotion']][p]+=1;correct+=int(p==s['emotion'])
    metrics={}
    for e in LABELS:
        tp=matrix[e][e];support=sum(matrix[e].values());pred=sum(matrix[x][e] for x in LABELS)
        precision=tp/pred if pred else 0;recall=tp/support if support else 0
        metrics[e]={'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0,'support':support}
    times=sorted(r['latency_seconds'] for r in done)
    confusion=sorted([{'truth':e,'prediction':p,'count':matrix[e][p]} for e in LABELS for p in LABELS if e!=p and matrix[e][p]],key=lambda x:-x['count'])
    return {'completed':len(done),'valid':len(valid),'correct':correct,'pending':len(rows)-len(done),'accuracy_completed':correct/len(done) if done else None,'accuracy_all_lower_bound':correct/len(rows),'macro_f1_completed':sum(x['f1'] for x in metrics.values())/6 if done else None,'json_valid_rate':sum(r['json_valid'] for r in done)/len(done) if done else None,'schema_valid_rate':len(valid)/len(done) if done else None,'latency_mean':statistics.mean(times) if times else None,'latency_p95':times[min(len(times)-1,__import__('math').ceil(.95*len(times))-1)] if times else None,'prediction_counts':{e:sum(matrix[t][e] for t in LABELS) for e in LABELS},'confusion':matrix,'per_class':metrics,'top_confusions':confusion[:5],'error_counts':dict(collections.Counter(('http_'+str(r['http_status']) if r.get('http_status') not in [None,200,101] else r.get('error','').split(':')[0]) for r in done if r.get('error')))}
def export():
    rows=json.loads((OUT/'manifest.json').read_text());models=json.loads((OUT/'models.json').read_text());sampling=json.loads((OUT/'sampling.json').read_text())
    records={};summaries={};flat=[]
    for m in models:
        rr=[];first=[];all_attempts=[]
        for s in rows:
            path=OUT/'results'/m['id']/(s['sample_id']+'.json')
            try:r=json.loads(path.read_text()) if path.exists() else None
            except json.JSONDecodeError:r=None
            rr.append(r)
            archived=[]
            for ap in (OUT/'attempts'/m['id']).glob(s['sample_id']+'_*.json'):
                archived.append(json.loads(ap.read_text()))
            attempts=sorted(archived+([r] if r else []),key=lambda a:a['started_at'])
            first.append(attempts[0] if attempts else None);all_attempts.extend(attempts)
            if r:
                # Public copy excludes raw transport events; original responses stay on disk.
                pub={k:v for k,v in r.items() if k not in ['events','parameters']};records.setdefault(s['sample_id'],{})[m['id']]=pub
                flat.append({**{k:s[k] for k in ['sample_id','emotion','intensity','actor','sentence']},'model':m['id'],'task':m['task'],'prediction':r.get('parsed',{}).get('emotion') if isinstance(r.get('parsed'),dict) else None,'json_valid':r['json_valid'],'schema_valid':r['schema_valid'],'latency_seconds':r['latency_seconds'],'error':r.get('error'),'raw_text':r.get('raw_text')})
        if m['task']=='emotion':
            summaries[m['id']]=compute(rows,rr)
            summaries[m['id']]['first_attempt']=compute(rows,first)
            summaries[m['id']]['by_intensity']={i:compute([s for s in rows if s['intensity']==i],[r for s,r in zip(rows,rr) if s['intensity']==i]) for i in ['LO','MD','HI','XX']}
        else:summaries[m['id']]={'completed':sum(r is not None for r in rr),'valid':sum(bool(r and r['schema_valid']) for r in rr),'pending':sum(r is None for r in rr),'error_counts':dict(collections.Counter(str(r.get('http_status',r.get('error',''))) for r in rr if r and r.get('error')))}
        sums=collections.Counter()
        for r in all_attempts:
            if r:
                for k,v in (r.get('usage') or {}).items():
                    if type(v) in (int,float):sums[k]+=v
        summaries[m['id']]['usage']=dict(sums)
        summaries[m['id']]['recorded_attempts']=len(all_attempts)
        summaries[m['id']]['http_429_attempts']=sum(r.get('http_status')==429 for r in all_attempts)
    blocked=json.loads((OUT/'blocked_models.json').read_text()) if (OUT/'blocked_models.json').exists() else {}
    protocol=json.loads((OUT/'protocol_notes.json').read_text()) if (OUT/'protocol_notes.json').exists() else {}
    data={'updated_at':datetime.now(timezone.utc).isoformat(),'sampling':sampling,'models':models,'summaries':summaries,'samples':rows,'results':records,'blocked_models':blocked,'protocol':protocol,'cost_note':'保留服务端 usage；实际账单不可由本地精确核实，不将 token 数冒充费用。','review_note':'声学证据尚未经过人工核听。分类正确不等于证据正确；Captioner 已取消。'}
    for p in [OUT/'results.json',PUBLIC/'results.json']:
        exported=data
        if p.parent==PUBLIC:
            exported={**data,'samples':[{**s,'audio':'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/'+s['original_filename']} for s in rows]}
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(exported,ensure_ascii=False));tmp.replace(p)
    with (OUT/'predictions.csv').open('w',newline='') as f:
        fields=['sample_id','emotion','intensity','actor','sentence','model','task','prediction','json_valid','schema_valid','latency_seconds','error','raw_text'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    (OUT/'predictions.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in flat)+'\n')
    (OUT/'metrics.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
    return data
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        d=export();print(json.dumps({m:s['completed'] for m,s in d['summaries'].items()}),flush=True)
        if not args.watch:break
        time.sleep(10)
