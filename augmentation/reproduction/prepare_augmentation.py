"""Create reproducible single-factor audio interventions and lossless listening assets."""
import concurrent.futures as cf, hashlib, json, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from run_augmentation import EXP, ROOT, atomic

RB='/opt/homebrew/bin/rubberband'
OPTIONS={'tempo_up':['-T','1.15'],'tempo_down':['-T','0.85'],
         'pitch_up':['-F','-p','2'],'pitch_down':['-F','-p','-2']}
def rms(x):return float(np.sqrt(np.mean(x*x)))
def transform(x,sr,options,folder):
    src=folder/'input.wav';dst=folder/'output.wav'
    sf.write(src,x,sr,subtype='FLOAT')
    subprocess.run([RB,'-3','-q',*options,str(src),str(dst)],check=True,capture_output=True)
    y,rate=sf.read(dst);assert rate==sr
    return y
def prepare(s):
    cache=EXP/'prepared'/(s['sample_id']+'.json')
    if cache.exists():return json.loads(cache.read_text())
    x,sr=sf.read(ROOT/'evaluation'/s['audio']);target=rms(x)
    arrays={'control':x,'volume_up':x*10**(3/20),'volume_down':x*10**(-3/20)};comp={};duration_errors={}
    with tempfile.TemporaryDirectory() as tmp:
        for c,opts in OPTIONS.items():
            y=transform(x,sr,opts,Path(tmp));factor=target/rms(y);comp[c]=20*np.log10(factor);arrays[c]=y*factor
            expected=len(x)/(1.15 if c=='tempo_up' else .85 if c=='tempo_down' else 1)
            duration_errors[c]=len(y)-round(expected)
            assert abs(duration_errors[c])<=2,(c,len(y),expected)
    gain=min(10**(-6/20),.95/max(float(np.max(np.abs(a))) for a in arrays.values()))
    out={**s,'common_gain_db':float(20*np.log10(gain)),'variants':{}}
    for c,y in arrays.items():
        name=hashlib.sha256(('20261129/'+s['sample_id']+'/'+c).encode()).hexdigest()[:24]
        pcm=np.rint(y*gain*32768).astype(np.int16)
        assert np.max(np.abs(y*gain))<1
        wav=EXP/'audio'/(name+'.wav');flac=ROOT/'github-pages/augmentation/audio'/(name+'.flac')
        wav.parent.mkdir(parents=True,exist_ok=True);flac.parent.mkdir(parents=True,exist_ok=True)
        sf.write(wav,pcm,sr,subtype='PCM_16');sf.write(flac,pcm,sr,subtype='PCM_16')
        recovered,_=sf.read(flac,dtype='int16');assert np.array_equal(pcm,recovered)
        z=pcm.astype(float)/32768
        out['variants'][c]={'wav':wav.name,'flac':'audio/'+flac.name,'sha256':hashlib.sha256(wav.read_bytes()).hexdigest(),
            'duration':len(z)/sr,'sample_rate':sr,'rms':rms(z),'peak':float(np.max(np.abs(z))),
            'rms_compensation_db':float(comp.get(c,0)),'duration_error_samples':duration_errors.get(c,0)}
    measured=20*np.log10(out['variants']['volume_up']['rms']/out['variants']['control']['rms'])
    assert abs(measured-3)<.01
    atomic(cache,out);return out
def main():
    samples=json.loads((ROOT/'evaluation/manifest.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        sr=16000;x=.2*np.sin(2*np.pi*220*np.arange(sr*3)/sr);checks={}
        for c,opts in OPTIONS.items():
            y=transform(x,sr,opts,Path(tmp));middle=y[sr//2:-sr//2]
            freq=float(np.fft.rfftfreq(len(middle),1/sr)[np.argmax(abs(np.fft.rfft(middle*np.hanning(len(middle)))))])
            expected=220*2**((2 if c=='pitch_up' else -2 if c=='pitch_down' else 0)/12)
            assert abs(freq-expected)<1.5
            checks[c]={'measured_frequency_hz':freq,'expected_frequency_hz':expected,'duration_seconds':len(y)/sr}
    with cf.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(prepare,samples))
    atomic(EXP/'manifest.json',rows)
    atomic(EXP/'protocol.json',{'samples':512,'conditions':list(rows[0]['variants']), 'emotion_requests':10752,'caption_requests':512,
        'volume_db':[-3,3],'tempo_multipliers':[.85,1.15],'pitch_semitones':[-2,2],'rubberband_engine':'4.0.0 R3',
        'headroom':'All seven variants share at least -6 dB gain; further shared attenuation if any peak exceeds 0.95.',
        'rms_matching':'Tempo/pitch output RMS matched to source before common gain; no inter-speaker normalization.',
        'captions':'Unmodified original anonymous WAV; exact user acoustic prompt.',
        'labels':'Inherited source labels are not revalidated ground truth for manipulated audio.',
        'synthetic_validation':checks,'maximum_peak':max(v['peak'] for s in rows for v in s['variants'].values()),
        'additional_attenuation_samples':sum(s['common_gain_db']< -6.001 for s in rows)})
    print('Prepared',len(rows),'sources,',len(rows)*7,'variants; synthetic frequency, duration, clipping and lossless roundtrip checks passed.',flush=True)
if __name__=='__main__':main()
