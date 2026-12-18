"""Paired speaker bootstrap of out-of-fold emotion predictions.

Conditional on fitted models. Each resampling unit is an entire actor.
"""
import csv
import numpy as np

def macro_f1(c):
    diagonal = np.diagonal(c,axis1=-2,axis2=-1)
    return (2*diagonal / (c.sum(-2)+c.sum(-1))).mean(-1)

d=np.load('results/predictions.npz')
meta=np.array([s.split('-') for s in d['ids']],int)
actor=meta[:,6]-1
truth=meta[:,2]-1
ix=np.random.default_rng(42).integers(0,24,(10000,24))
def distribution(name):
    pred=d[name+'_emotion']-1
    cm=np.zeros((24,8,8),int)
    np.add.at(cm,(actor,truth,pred),1)
    return macro_f1(cm.sum(0)),macro_f1(cm[ix].sum(1))

full, draws=distribution('C1-8')
rows=[]
for name in ['C1-8','MFCC','C1']+['without-C'+str(i) for i in range(1,9)]:
    score,sample=distribution(name)
    rows.append([name,score,*np.quantile(sample,[.025,.975]),full-score,
                 *np.quantile(draws-sample,[.025,.975])])
with open('results/uncertainty.csv','w',newline='') as f:
    csv.writer(f).writerows([['features','macro_f1','low','high','full_minus_features','diff_low','diff_high'],*rows])
