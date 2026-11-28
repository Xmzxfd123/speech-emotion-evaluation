"""Check sample mapping, DSP invariants, recorded inputs and exported metrics."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import soundfile as sf
from run_augmentation import ROOT,EXP,MODELS,CONDITIONS

def main():
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true');args=p.parse_args()
    rows=json.loads((EXP/'manifest.json').read_text());assert len(rows)==512
    assert len({s['sample_id'] for s in rows})==512
    assert len({v['wav'] for s in rows for v in s['variants'].values()})==3584
    emotion_hash=hashlib.sha256((EXP/'prompts/emotion.txt').read_bytes()).hexdigest()
    acoustic_hash=hashlib.sha256((EXP/'prompts/acoustic.txt').read_bytes()).hexdigest()
    counts={m:0 for m in MODELS};counts.update(captions=0,moss=0)
    for s in rows:
        original=ROOT/'evaluation'/s['audio'];assert hashlib.sha256(original.read_bytes()).hexdigest()==s['sha256']
        source,sr=sf.read(original);control=None
        for c in CONDITIONS:
            v=s['variants'][c];wav=EXP/'audio'/v['wav']
            assert hashlib.sha256(wav.read_bytes()).hexdigest()==v['sha256']
            pcm,rate=sf.read(wav,dtype='int16');lossless,_=sf.read(ROOT/'github-pages/augmentation'/v['flac'],dtype='int16')
            assert np.array_equal(pcm,lossless) and rate==sr and max(abs(pcm.astype(np.int32)))<32767
            duration=len(pcm)/rate;assert abs(duration-v['duration'])<1e-8
            expected=len(source)/(1.15 if c=='tempo_up' else .85 if c=='tempo_down' else 1)
            assert abs(len(pcm)-expected)<=2
            signal=pcm.astype(float)/32768
            if c=='control':
                control=signal
                expected_pcm=np.rint(source*10**(s['common_gain_db']/20)*32768).astype(np.int16)
                assert np.array_equal(pcm,expected_pcm)
            ratio=20*np.log10(np.sqrt(np.mean(signal**2))/np.sqrt(np.mean(control**2)))
            target=3 if c=='volume_up' else -3 if c=='volume_down' else 0
            assert abs(ratio-target)<.01,(s['sample_id'],c,ratio)
            for m in MODELS:
                path=EXP/'results'/m/c/(s['sample_id']+'.json')
                if not path.exists():continue
                r=json.loads(path.read_text());assert r['sample_id']==s['sample_id'] and r['model']==m and r['condition']==c
                assert r['audio_sha256']==v['sha256'] and r['prompt_sha256']==emotion_hash;counts[m]+=1
        cap=EXP/'captions'/(s['sample_id']+'.json')
        if cap.exists():
            r=json.loads(cap.read_text());assert r['audio_sha256']==s['sha256'] and r['prompt_sha256']==acoustic_hash;counts['captions']+=1
        moss=ROOT/'evaluation/results/MOSS-Audio-4B-Instruct'/(s['sample_id']+'.json')
        if moss.exists():
            r=json.loads(moss.read_text());assert r['audio_sha256']==s['sha256'] and r['prompt_sha256']==emotion_hash;counts['moss']+=1
    if args.complete:assert counts=={**{m:3584 for m in MODELS},'captions':512,'moss':512},counts
    public=ROOT/'github-pages/augmentation';summary=json.loads((public/'summary.json').read_text())
    for m in MODELS:
        controls=json.loads((public/'results'/m/'control.json').read_text())
        for c in CONDITIONS:
            records=json.loads((public/'results'/m/(c+'.json')).read_text());metric=summary['models'][m][c]
            assert len(records)==metric['completed']
            correct=sum(bool((r:=records.get(s['sample_id'])) and r['schema_valid'] and r['parsed']['emotion']==s['emotion']) for s in rows)
            assert correct==metric['correct']
            pairs=[(controls[sid],r) for sid,r in records.items() if sid in controls and controls[sid]['schema_valid'] and r['schema_valid']]
            assert len(pairs)==metric['paired']['valid_pairs']
            assert sum(a['parsed']['emotion']!=b['parsed']['emotion'] for a,b in pairs)==metric['paired']['flips']
    print('PASS: 512 unique sources, 3584 lossless variants, gain/duration/no-clipping, input hashes, sample mapping, exported paired metrics.',counts)
if __name__=='__main__':main()
