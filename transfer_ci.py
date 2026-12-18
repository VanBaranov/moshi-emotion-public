"""Paired speaker bootstrap for text transfer, conditional on fitted models."""
import csv
import numpy as np

def macro(cm):
    return (2*np.diagonal(cm,axis1=-1,axis2=-2)/(cm.sum(-1)+cm.sum(-2))).mean(-1)

d=np.load('results/control_predictions.npz')
y,a=np.array([s.split('-') for s in d['ids']],int)[:,[2,6]].T-1
draws=np.random.default_rng(42).integers(0,24,(10000,24))
rows=[]
for name in ['both','C1','C1-3','C1-8']:
    scores=[]
    for split in ['same_text','speaker_text']:
        pred=d[split+'_'+name]-1
        assert np.all((0<=pred)&(pred<8))
        cm=np.zeros((24,8,8),int)
        np.add.at(cm,(a,y,pred),1)
        scores.append((macro(cm.sum(0)),macro(cm[draws].sum(1))))
    diff=scores[0][1]-scores[1][1]
    rows.append([name,scores[0][0]-scores[1][0],*np.quantile(diff,[.025,.975])])
with open('results/transfer_ci.csv','w',newline='') as f:
    csv.writer(f).writerows([['features','same_minus_other','low','high'],*rows])
