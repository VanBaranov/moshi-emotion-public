"""Post-hoc diagnostics for C1 token 948 on validation speakers."""
import csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile

rows=[]
for path in sorted(Path('cache/clean/tokens').glob('*.npy')):
    _,_,e,i,p,r,a=map(int,path.stem.split('-'))
    if a<=12:
        continue
    z=np.load(path)[0]
    idx=np.flatnonzero(z==948)
    sr,x=wavfile.read(f'cache/clean/Actor_{a:02}/{path.stem}.wav')
    x=x.astype(float)/32768
    if x.ndim==2:
        x=x.mean(1)
    rms=10*np.log10(np.mean(x*x)+1e-12)
    edge=int(any((idx<4)|(idx>=len(z)-4)))
    middle=int(any((idx>=4)&(idx<len(z)-4)))
    fixed=[]
    for folder in ('level','level26'):
        file=Path('cache')/folder/path.name
        fixed.append(int(948 in np.load(file)[0]) if file.exists() else -1)
    rows.append([path.stem,e,p,i,rms,int(len(idx)>0),edge,middle,*fixed])
with open('results/token948.csv','w',newline='') as f:
    csv.writer(f).writerows([['id','emotion','phrase','intensity','rms','hit','edge','middle','fixed21','fixed26'],*rows])
d=np.array([r[1:] for r in rows])
for name,mask in [('all',d[:,0]>0),('phrase1',d[:,1]==1),('phrase2',d[:,1]==2),
                  ('normal',d[:,2]==1),('strong',d[:,2]==2),('paired',d[:,-1]>=0)]:
    for calm in (True,False):
        subset=d[mask&((d[:,0]==2)==calm)]
        print(name,calm,len(subset),subset[:,4:].sum(0))
for hit in [0,1]:
    print('hit',hit,'median RMS',np.median(d[d[:,4]==hit,3]))
