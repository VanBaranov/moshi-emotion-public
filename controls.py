"""Exploratory controls for speaker, text and coarse acoustic cues."""
from pathlib import Path
import csv
import numpy as np
from scipy.io import wavfile
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from probe import histogram, predict

root = Path("cache/clean")
ids = np.load(root/"mfcc.npz")["ids"]
y, intensity, phrase, rep, actor = np.array([s.split('-') for s in ids],int)[:,2:].T
fold = ((actor-1)//2)%4
tokens = [np.load(root/"tokens"/(s+".npy")) for s in ids]
grams = [histogram([z[k] for z in tokens]) for k in range(8)]
kernels = {"C1":grams[0], "C1-3":sum(grams[:3])/3, "C1-8":sum(grams)/8}

def acoustics(s):
    sr,x = wavfile.read(root/("Actor_"+s[-2:])/(s+".wav"))
    assert x.dtype == np.int16
    x=x.astype(float)/32768
    if x.ndim==2:
        x=x.mean(1)
    return 10*np.log10(np.mean(x*x)+1e-12),len(x)/sr

X=np.array([acoustics(s) for s in ids])
rows=[]
out={"ids":ids,"acoustics":X}
for mode in ['speaker','same_text','speaker_text','matched48']:
    if mode=='matched48':
        test=(actor<=4)&(intensity==1)&(rep==1)&(y<=6)
        train=(actor>4)&(intensity==1)&(rep==1)&(y<=6)
        assert train.sum()==240 and test.sum()==48
        splits=[(train,test)]
    elif mode=='same_text':
        splits=[((fold!=f)&(phrase==p),(fold==f)&(phrase==p)) for f in range(4) for p in (1,2)]
    elif mode=='speaker_text':
        splits=[((fold!=f)&(phrase!=p),(fold==f)&(phrase==p)) for f in range(4) for p in (1,2)]
    else:
        splits=[(fold!=f,fold==f) for f in range(4)]
    for name in ['RMS','duration','both',*kernels]:
        pred=np.zeros_like(y)
        for train,test in splits:
            assert not set(actor[train]) & set(actor[test])
            assert not pred[test].any()
            if mode=='speaker_text':
                assert not set(phrase[train]) & set(phrase[test])
            if name in kernels:
                K=kernels[name]
            else:
                x=X[:,{'RMS':[0],'duration':[1],'both':[0,1]}[name]]
                x=StandardScaler().fit(x[train]).transform(x)
                K=x@x.T
            pred[test]=predict(K,y,train,test)
        keep=pred>0
        assert keep.sum()==(48 if mode=='matched48' else 1440)
        if mode=='speaker' and name in kernels:
            assert np.array_equal(pred,np.load('results/predictions.npz')[name+'_emotion'])
        rows.append([mode,name,train.sum(),keep.sum(),accuracy_score(y[keep],pred[keep]),
                     f1_score(y[keep],pred[keep],average='macro')])
        out[mode+'_'+name]=pred
np.savez_compressed('results/control_predictions.npz',**out)
with open('results/controls.csv','w',newline='') as f:
    csv.writer(f).writerows([['split','features','train_per_fold','n','accuracy','macro_f1'],*rows])
labels=['neutral','calm','happy','sad','angry','fearful','disgust','surprised']
cm=confusion_matrix(y,out['speaker_C1-3'])
with open('results/confusion.csv','w',newline='') as f:
    csv.writer(f).writerows([['truth/pred',*labels],*[[l,*r] for l,r in zip(labels,cm)]])
