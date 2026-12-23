"""Score model folders on every board/negative test set over several thresholds.

Run from the repo root: score_chinese_models.py MODEL_DIR [MODEL_DIR ...]
Columns: one per folder in data/board/new_sessions (hits), session3 hits/15,
DSPSpeech-files/60, AISHELL-files/50, wrong commands.
A speaker listed in the model's training_manifests is a training replay, not a test.
"""
import sys,json,glob,pickle,os,numpy as np
sys.path[:0]=['tools/host_test','training']
from pathlib import Path
import eval_chinese_stream as E, features as F, tensorflow as tf
from audio_filter import highpass
from scipy.io import wavfile
from scipy.signal import resample_poly
def load(f):
  sr,r=wavfile.read(f); x=r.astype('f')
  if x.ndim==2:x=x.mean(1)
  if np.issubdtype(r.dtype,np.integer): x/=np.iinfo(r.dtype).max
  return x if sr==16000 else resample_poly(x,16000,sr).astype('f')
S=[]
NEW=sorted(str(p) for p in Path('data/board/new_sessions').iterdir() if p.is_dir())
for n,d,g in [(Path(p).name,p,'man*') for p in NEW]+[('sess3','data/board/chinese','man*session3*')]:
  for it in json.load(open(glob.glob(d+'/'+g)[0]))['recordings']:
    S.append((n,load(d+'/'+it['file']),'mute' if it['label']=='shut_up' else it['label'],it['cue_seconds']))
for n,d in [('DSP','data/external/dspspeech20_negatives/test'),('AIS','data/external/aishell3_negatives/test')]:
  for f in sorted(Path(d).rglob('*.wav')):
    x=load(f); S.append((n,np.pad(x*.005/(np.sqrt((x*x).mean())+1e-8),(16000,16000)),None,None))
# hold=... below is KWS_HOLD_COUNTS
DECISION=.512-1e-3  # same wait as KWS_DECISION_FRAMES in the firmware
W=[]
for n,x,l,c in S:
  fr=F.frames_logmel(highpass(x,300)); e=np.arange(92,len(fr)+1,8)
  W.append((F.normalize(np.stack([fr[i-92:i] for i in e]))[...,None],(e*F.HOP+F.N_FFT-F.HOP)/F.SR))
A=np.concatenate([w for w,_ in W]); cut=np.cumsum([len(w) for w,_ in W])[:-1]
def score(p):
  m=tf.keras.models.load_model(p); P=np.split(m.predict(A,batch_size=512,verbose=0),cut); return P
def summ(P,L,th):
  r={k:0 for k in[Path(p).name for p in NEW]+['sess3','DSP','AIS']}; wrong=0
  for (n,x,l,c),(w,t),s in zip(S,W,P):
    ev=E.events(t,s,th,3,2.8-1e-3,DECISION,hold=[0,4,4,4,4,4,5,4,6,4],flush=False)
    if l is None: r[n]+=bool(ev)
    else:
      for q in c:
        near=[L[b] for a,b,_ in ev if q<=a<=q+2.8]; r[n]+=l in near; wrong+=bool(near) and l not in near
  return r,wrong
if __name__=='__main__':
  print('order:',[Path(p).name for p in NEW]+['sess3','DSP','AIS'])
  for d in sys.argv[1:]:
    p=Path(d); L=json.load(open(p/'labels.json')); P=score(p/'music_commands.keras')
    for th in(.6,.7,.8,.9,.95): r,w=summ(P,L,th); print(p.name,th,*r.values(),'wrong',w,flush=True)
