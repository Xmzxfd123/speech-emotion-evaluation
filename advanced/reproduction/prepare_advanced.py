"""Select strictly unanimous audio-only targets, match neutral references, concatenate once."""
import collections,csv,hashlib,json,random,shutil
from pathlib import Path
import numpy as np
import soundfile as sf
from run_augmentation import ROOT,atomic
OUT=ROOT/'evaluation/advanced';PUBLIC=ROOT/'github-pages/advanced';SOURCE=ROOT/'data/crema-d/extracted/data/AudioWAV'
LABELS={'ANG':('A','anger'),'DIS':('D','disgust'),'FEA':('F','fear'),'HAP':('H','happy'),'NEU':('N','neutral'),'SAD':('S','sad')}
def materialize(stem):
    sid='u_'+hashlib.sha256(('unanimous-20261128/'+stem).encode()).hexdigest()[:16]
    pcm,sr=sf.read(SOURCE/(stem+'.wav'),dtype='int16');assert sr==16000 and pcm.ndim==1
    wav=OUT/'audio'/(sid+'.wav');flac=PUBLIC/'audio'/(sid+'.flac')
    wav.parent.mkdir(parents=True,exist_ok=True);flac.parent.mkdir(parents=True,exist_ok=True)
    sf.write(wav,pcm,sr,subtype='PCM_16');sf.write(flac,pcm,sr,subtype='PCM_16')
    assert np.array_equal(sf.read(flac,dtype='int16')[0],pcm)
    actor,sentence,emotion,intensity=stem.split('_')
    return {'sample_id':sid,'original_filename':stem+'.wav','actor':actor,'sentence':sentence,'emotion':LABELS[emotion][1],'intensity':intensity,'audio':'audio/'+wav.name,'flac':'audio/'+flac.name,'duration':len(pcm)/sr,'sha256':hashlib.sha256(wav.read_bytes()).hexdigest()}
def main():
    table=ROOT/'data/crema-d/metadata_official/tabulatedVotes.csv';votes={}
    for r in csv.DictReader(table.open()):
        if int(r[''])//100000!=1:continue
        n=int(r['numResponses']);counts={k:int(r[k]) for k in 'ADFHNS'};assert sum(counts.values())==n
        votes[r['fileName']]={'count':n,'votes':counts,'target_votes':counts[LABELS[r['fileName'].split('_')[2]][0]]}
    eligible=[stem for stem,v in votes.items() if v['count']>0 and v['target_votes']==v['count']]
    pools={code:sorted(stem for stem in eligible if stem.split('_')[2]==code) for code in LABELS}
    quotas={code:0 for code in LABELS}
    while sum(quotas.values())<128:
        for code in LABELS:
            if sum(quotas.values())<128 and quotas[code]<len(pools[code]):quotas[code]+=1
    rng=random.Random(20261128);chosen=[];actors=collections.Counter();phrases=collections.Counter();strengths=collections.Counter()
    for code in sorted(LABELS,key=lambda c:len(pools[c])):
        pool=pools[code].copy();rng.shuffle(pool)
        for _ in range(quotas[code]):
            def score(stem):
                a,p,e,i=stem.split('_');return (10/(1+actors[a])+2/(1+phrases[p])+1/(1+strengths[i]))
            stem=max(pool,key=score);pool.remove(stem);chosen.append(stem);a,p,e,i=stem.split('_');actors[a]+=1;phrases[p]+=1;strengths[i]+=1
    rng.shuffle(chosen);rows=[]
    for stem in chosen:
        s=materialize(stem);s['audience']=votes[stem];s['audience']['agreement_with_label']=1.0
        refs=[f for f in votes if f.split('_')[0]==s['actor'] and f.split('_')[2]=='NEU' and f not in chosen]
        assert refs,'No independent neutral reference for '+s['sample_id']
        def ref_score(f):
            v=votes[f];ratio=v['votes']['N']/v['count'];same=f.split('_')[1]==s['sentence']
            return (ratio==1,ratio>.5,same,ratio,v['count'],f)
        ref=max(refs,key=ref_score);s['reference']=materialize(ref);s['reference']['audience']=votes[ref]
        s['reference']['same_sentence']=ref.split('_')[1]==s['sentence'];assert s['reference']['sample_id']!=s['sample_id'];rows.append(s)
    atomic(OUT/'manifest.json',rows);atomic(PUBLIC/'manifest.json',rows)
    shuffled=rows.copy();rng.shuffle(shuffled);cursor=0;mixtures=[]
    for size,count in [(2,31),(3,22)]:
        for _ in range(count):
            group=shuffled[cursor:cursor+size];cursor+=size;sid='m_'+hashlib.sha256('/'.join(s['sample_id'] for s in group).encode()).hexdigest()[:16]
            parts=[];segments=[];offset=0
            for index,s in enumerate(group,1):
                pcm,sr=sf.read(OUT/s['audio'],dtype='int16')
                if index>1:parts.append(np.zeros(5600,dtype=np.int16));offset+=5600
                segments.append({'index':index,'sample_id':s['sample_id'],'emotion':s['emotion'],'actor':s['actor'],'start_seconds':offset/16000,'end_seconds':(offset+len(pcm))/16000});parts.append(pcm);offset+=len(pcm)
            audio=np.concatenate(parts);wav=OUT/'audio'/(sid+'.wav');flac=PUBLIC/'audio'/(sid+'.flac');sf.write(wav,audio,16000,subtype='PCM_16');sf.write(flac,audio,16000,subtype='PCM_16')
            mixtures.append({'sample_id':sid,'part_count':size,'audio':'audio/'+wav.name,'flac':'audio/'+flac.name,'duration':len(audio)/16000,'sha256':hashlib.sha256(wav.read_bytes()).hexdigest(),'segments':segments})
    used=[s['sample_id'] for m in mixtures for s in m['segments']];assert len(used)==128 and len(set(used))==128 and set(used)=={s['sample_id'] for s in rows}
    atomic(OUT/'mixtures.json',mixtures);atomic(PUBLIC/'mixtures.json',mixtures)
    protocol={'seed':20261128,'population':7442,'rating_source':'CREMA-D tabulatedVotes.csv, queryType=1 (audio-only)','rating_sha256':hashlib.sha256(table.read_bytes()).hexdigest(),'criterion':'Every audio-only voter chose the dataset target emotion; no threshold relaxation.',
        'eligible':len(eligible),'eligible_per_class':{LABELS[c][1]:len(pools[c]) for c in LABELS},'selected_per_class':dict(collections.Counter(s['emotion'] for s in rows)),'speakers':len(actors),'sentences':len(phrases),'intensities':dict(strengths),
        'reference':'Same speaker, dataset neutral, independent file outside the selected targets. Prefer unanimous neutral, then strict-majority neutral, then same sentence, then highest neutral vote fraction. Reference may be reused across targets.',
        'reference_unanimous_count':sum(s['reference']['audience']['target_votes']==s['reference']['audience']['count'] for s in rows),
        'mixtures':{'two_part':31,'three_part':22,'source_occurrences':128,'unique_sources':128,'gap_seconds':.35,'gain_normalization':False,'known_part_count_in_prompt':True,'boundaries_sent_to_model':False,'same_emotion_adjacencies':sum(a['emotion']==b['emotion'] for m in mixtures for a,b in zip(m['segments'],m['segments'][1:]))},
        'inference':'Non-thinking settings retained for task 2 per explicit user reply; all three APIs and MOSS.',
        'limitations':['Unanimous subset is selected for perceptual clarity and is not representative of all CREMA-D.','Classes are imbalanced because only 2 disgust and 6 sad clips meet unanimity.','Audience agreement uses a finite number of raters and is not an objective emotional truth.','Random concatenation can change speaker and lexical context; known part count and inserted silence simplify segmentation.','No new human ratings exist for the concatenated full audio.']}
    atomic(OUT/'protocol.json',protocol);atomic(PUBLIC/'protocol.json',protocol)
    prompts=OUT/'prompts';prompts.mkdir(parents=True,exist_ok=True);base=(ROOT/'情绪识别提示词.txt').read_text();(prompts/'single.txt').write_text(base)
    reference_base=base.replace('本次提供的一条音频','本次提供的第二条目标音频')
    reference_base=reference_base.replace('仅使用本次音频。不要使用文件名、路径、样本编号、演员身份、数据集知识、参考标签或其他样本推断答案。','仅使用本次两条音频：第一条用于中性基线比较，第二条为预测对象。不要使用文件名、路径、样本编号、演员身份、数据集知识、目标的参考标签或本次输入之外的样本推断答案。')
    (prompts/'reference.txt').write_text('本次输入按顺序包含两条独立音频：第一条是同一说话人的中性情绪参考，第二条是待识别的目标音频。只对第二条目标音频输出情绪判断；第一条只提供该说话人的相对声学基线，不是待预测对象。两条台词可能不同。比较目标与参考的音高起伏、感知音量、语速、停顿、重音及声音质量，只写可听见的差异；不要把词义、录音增益或台词差异当作情绪变化，不要默认目标一定不是neutral。不要输出参考音频的分类，也不要把两条合成一个全局情绪。若参考不可用但目标可辨识，仍依据目标判断，并简要说明参考限制。\n\n'+reference_base)
    common='你是一名语音情绪识别评估员。本次提供一条由{count}个原始单情绪语音片段按时间顺序拼接的音频，片段之间有短静音。不同片段可能由不同说话人说出，相邻片段可以具有相同或不同的情绪。请按顺序分别识别每个原始片段的情绪，恰好输出{count}个结果；即使相邻情绪相同也不要合并。不要把说话人变化等同于情绪变化，不要把插入的静音单独识别为片段。仅依据可听见的声音表现，不能仅凭台词词义判断，不猜测人物真实心理。\n每段emotion只能为anger、disgust、fear、happy、neutral、sad之一。evidence使用一至两句中文，描述该段实际音高、音量、语速、停顿、重音或声音质量依据；不编造可听线索。不确定时保留最有依据的判断并降低confidence。confidence为0到1的数字，代表自评把握。\n只输出一个标准JSON对象，顶层恰好为segments；segments是长度为{count}的数组。每个元素恰好包含index、emotion、evidence、confidence四个字段。index为从1开始连续递增的整数，严格对应音频中的原片段顺序；不输出时间戳。不输出Markdown、额外字段或JSON以外的文字。'
    for n in [2,3]:(prompts/f'multi{n}.txt').write_text(common.format(count=n))
    print(json.dumps(protocol,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
