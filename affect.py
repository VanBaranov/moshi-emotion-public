"""Exploratory 2x2 category proxies and independent speaker validation of tokens."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from probe import histogram, predict

def save(name, header, rows):
    with open('results/'+name+'.csv','w',newline='') as f:
        csv.writer(f).writerows([header.split(),*rows])

data=np.load('results/control_predictions.npz')
ids=data['ids']
emotion, intensity, phrase, rep, actor=np.array([s.split('-') for s in ids],int)[:,2:].T
tokens=[np.load(Path('cache/clean/tokens')/(s+'.npy')) for s in ids]
assert len(ids)==1440 and len(set(ids))==1440
labels='neutral calm happy sad angry fearful disgust surprised'.split()

# Candidate search uses actors 01-12 only. Each actor has the same number
# of recordings per emotion. Presence counts once per clip regardless of repeats.
pres=np.zeros((1440,8*2048),bool)
for i,z in enumerate(tokens):
    pres[i,(z+2048*np.arange(8)[:,None]).ravel()]=True
by_actor=np.stack([pres[actor==a].sum(0) for a in range(1,25)])
rows=[]
details=[]
for e,label in enumerate(labels,1):
    pos=np.stack([pres[(actor==a)&(emotion==e)].sum(0) for a in range(1,25)])
    n=4 if e==1 else 8
    diff=pos/n-(by_actor-pos)/(60-n)
    rank=diff[:12].mean(0)
    # Require presence among at least half the discovery actors for this emotion.
    rank[(pos[:12]>0).sum(0)<6]=-np.inf
    idx=rank.argmax()
    assert np.isfinite(rank[idx])
    k,t=divmod(idx,2048)
    d=diff[12:,idx]
    wins=int((d>0).sum())
    ties=int((d==0).sum())
    p=binomtest(wins,12-ties,0.5,alternative='greater').pvalue if ties<12 else 1
    rows.append([label,k+1,t,rank[idx],pos[12:,idx].mean()/n,
                 (by_actor[12:,idx]-pos[12:,idx]).mean()/(60-n),d.mean(),wins,ties,p,min(1,8*p)])
    for i,delta in enumerate(d,13):
        details.append([label,k+1,t,i,delta])
save('token_hits','emotion codebook token discovery_gap target_rate other_rate validation_gap wins ties p p_adj',rows)
save('token_actors','emotion codebook token actor gap',details)

# Factorial subset: calm (+,low), happy (+,high), sad (-,low), angry (-,high).
mask=np.isin(emotion,[2,3,4,5])
e=emotion[mask]
assert len(e)==768 and np.all(np.bincount(e)[2:]==192)
groups=((actor[mask]-1)//2)%4
A=np.isin(e,[3,5]).astype(int)
V=np.isin(e,[2,3]).astype(int)
zs=[z for z,keep in zip(tokens,mask) if keep]
grams=[histogram([z[k] for z in zs]) for k in range(8)]
kernels={f'C{k+1}':g for k,g in enumerate(grams)}
kernels.update({'C1-3':sum(grams[:3])/3,'C1-8':sum(grams)/8})
rows=[]
out={'ids':ids[mask],'arousal':A,'valence':V}
for axis,y,other in [('arousal',A,V),('valence',V,A)]:
    for mode in ('mixed','within','transfer'):
        for name in ['RMS_duration',*kernels]:
            pred=np.full(len(y),-1)
            for g in range(4):
                for v in ([0] if mode=='mixed' else [0,1]):
                    tr=groups!=g
                    te=groups==g
                    if mode!='mixed':
                        te &= other==v
                        tr &= other==(v if mode=='within' else 1-v)
                    assert np.all(pred[te]==-1) and y[te].mean()==y[tr].mean()==.5
                    if mode=='transfer':
                        assert set(e[tr]).isdisjoint(e[te])
                    if name=='RMS_duration':
                        X=data['acoustics'][mask]
                        x=StandardScaler().fit(X[tr]).transform(X)
                        K=x@x.T
                    else:
                        K=kernels[name]
                    pred[te]=predict(K,y,tr,te)
            assert np.all(pred>=0)
            out[f'{axis}_{mode}_{name}']=pred
            rows.append([axis,mode,name,tr.sum(),len(y),accuracy_score(y,pred),
                         f1_score(y,pred,average='macro'),(pred[other==0]==y[other==0]).mean(),
                         (pred[other==1]==y[other==1]).mean()])
save('affect','axis mode features train_n test_total accuracy macro_f1 acc_other_0 acc_other_1',rows)
np.savez_compressed('results/affect_predictions.npz',**out)
