"""Freeze two 120-audio review cohorts drawn exclusively from the original 512."""
import collections,csv,hashlib,json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'evaluation/delivery'
def main():
    OUT.mkdir(exist_ok=True);target=OUT/'selection.json'
    if target.exists():print('Using frozen selection:',target);return
    source=ROOT/'evaluation/manifest.json';rows=json.loads(source.read_text());table=ROOT/'data/crema-d/metadata_official/tabulatedVotes.csv';votes={}
    for r in csv.DictReader(table.open()):
        if int(r[''])//100000==1:votes[r['fileName']]=r
    codes={'anger':'A','disgust':'D','fear':'F','happy':'H','neutral':'N','sad':'S'}
    enriched=[]
    for s in rows:
        r=votes[s['original_filename'][:-4]];counts={emotion:int(r[code]) for emotion,code in codes.items()};n=int(r['numResponses']);assert sum(counts.values())==n
        enriched.append({**s,'audience_votes':counts,'audience_count':n,'target_votes':counts[s['emotion']],'target_vote_fraction':counts[s['emotion']]/n,'strict_majority_match':counts[s['emotion']]>n/2})
    random_set=random.Random(2026112801).sample(enriched,120)
    eligible=[s for s in enriched if s['strict_majority_match']];rng=random.Random(2026112802)
    quotas={e:0 for e in codes};pools={e:[s for s in eligible if s['emotion']==e] for e in codes}
    while sum(quotas.values())<min(120,len(eligible)):
        for e in codes:
            if sum(quotas.values())<min(120,len(eligible)) and quotas[e]<len(pools[e]):quotas[e]+=1
    consensus=[]
    for e in codes:consensus.extend(rng.sample(pools[e],quotas[e]))
    selected={s['sample_id'] for s in consensus};fallback=120-len(consensus)
    if fallback:consensus.extend(rng.sample([s for s in enriched if s['sample_id'] not in selected],fallback))
    rng.shuffle(consensus)
    sets={'random120':random_set,'majority120':consensus};ids={k:{s['sample_id'] for s in v} for k,v in sets.items()}
    union=[{**s,'datasets':[k for k in sets if s['sample_id'] in ids[k]]} for s in enriched if any(s['sample_id'] in v for v in ids.values())]
    protocol={'source_count':512,'random_seed':2026112801,'majority_seed':2026112802,'criterion':'Audio-only (queryType=1) target votes > 50% of all votes; strict majority, not unanimity. Explicitly selected by user.',
        'random_method':'Uniform random sample without replacement from original 512.', 'majority_method':'Select within original 512; water-fill class quotas then random sampling within each class.',
        'eligible_majority_count':len(eligible),'fallback_count':fallback,'class_counts':{k:dict(collections.Counter(s['emotion'] for s in v)) for k,v in sets.items()},'overlap_count':len(ids['random120']&ids['majority120']),'unique_audio_count':len(union),
        'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'votes_sha256':hashlib.sha256(table.read_bytes()).hexdigest(),'qwen_audio_scope':'Only this union; shared samples inferred once, used in both cohort summaries. Old 128 and full 512 cancelled.'}
    target.write_text(json.dumps({'protocol':protocol,'sets':sets,'union':union},ensure_ascii=False,indent=2))
    (OUT/'manifest.json').write_text(json.dumps(union,ensure_ascii=False,indent=2))
    for name,items in sets.items():
        (OUT/(name+'.json')).write_text(json.dumps(items,ensure_ascii=False,indent=2))
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            fields=['sample_id','original_filename','actor','sentence','emotion','intensity','duration','audience_count','target_votes','target_vote_fraction','strict_majority_match'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(items)
    print(json.dumps(protocol,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
