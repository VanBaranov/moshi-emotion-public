"""Recompute all metrics from held-out predictions and check class support."""
import csv
import numpy as np
from sklearn.metrics import f1_score
from pathlib import Path

d=np.load('results/predictions.npz')
ids=d['ids']
meta=np.array([s.split('-') for s in ids],int)
actor=meta[:,6]
assert np.array_equal(np.bincount(actor)[1:],np.full(24,60))
assert np.array_equal(np.bincount(meta[:,2])[1:],[96]+[192]*7)
assert set(meta[:,4])=={1,2}
rows=list(csv.DictReader(open('results/probes.csv')))
assert len(rows)==len(set((r['features'],r['task']) for r in rows))==104
for r in rows:
    y=meta[:,dict(emotion=2,intensity=3,phrase=4,speaker=6)[r['task']]]
    keep=meta[:,2]!=1 if r['task']=='intensity' else actor>0
    pred=d[r['features']+'_'+r['task']]
    assert np.all(pred[~keep]==0)
    assert keep.sum()==int(r['n'])
    assert np.isclose(np.mean(pred[keep]==y[keep]),float(r['accuracy']))
    assert np.isclose(f1_score(y[keep],pred[keep],average='macro'),float(r['macro_f1']))
print('Verified all 104 metric pairs against held-out predictions.')
