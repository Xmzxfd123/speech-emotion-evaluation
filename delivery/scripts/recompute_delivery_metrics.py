"""Recompute classification metrics from delivery JSONL using only the standard library."""
import collections,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];LABELS=['anger','disgust','fear','happy','neutral','sad']
def main():
    rows=[]
    for dataset in ['original512','random120','majority120']:
        groups=collections.defaultdict(list)
        for line in (ROOT/'predictions'/(dataset+'.jsonl')).read_text().splitlines():
            r=json.loads(line);groups[r['model']].append(r)
        for model,rr in groups.items():
            matrix={t:{p:0 for p in LABELS+['invalid']} for t in LABELS}
            for r in rr:matrix[r['ground_truth']][r['prediction'] if r['schema_valid'] else 'invalid']+=1
            f1=[]
            for label in LABELS:
                tp=matrix[label][label];fn=sum(matrix[label].values())-tp;fp=sum(matrix[t][label] for t in LABELS)-tp;f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
            rows.append({'dataset':dataset,'model':model,'sample_count':len(rr),'correct':sum(matrix[e][e] for e in LABELS),'accuracy':sum(matrix[e][e] for e in LABELS)/len(rr),'macro_f1':sum(f1)/6})
    with (ROOT/'metrics_recomputed.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    expected={(r['dataset'],r['model']):r for r in csv.DictReader((ROOT/'metrics_summary.csv').open(encoding='utf-8-sig'))}
    for r in rows:
        for metric in ['accuracy','macro_f1']:assert abs(r[metric]-float(expected[r['dataset'],r['model']][metric]))<1e-12
    print('PASS: independently recomputed',len(rows),'metric rows; all match metrics_summary.csv.')
if __name__=='__main__':main()
