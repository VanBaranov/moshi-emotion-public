"""Cross-check stimulus IDs against both Moshi runs and compare RMS conditions."""
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from probe import predict,histogram
from emotion_experiment.first_look import EMO

ids=sorted(p.stem for p in Path("cache/level").glob("*.npy"))
assert len(ids)==288
y,actor=np.array([s.split('-') for s in ids],int)[:,[2,6]].T
test=actor<=4
assert test.sum()==48
def key(s):
    _,_,e,i,p,r,a=map(int,s.split('-'))
    return f'A{a:02}_S{p}_{EMO[e-1]}_I{i:02}_R{r}'
runs=sorted(Path('data').glob('*main*.csv'))
assert len(runs)==2
for path in runs:
    rows=[r for r in csv.DictReader(path.open()) if r['kind']=='speech']
    assert {r['trial_id'] for r in rows}=={key(s)+'_seed'+str(j) for s in np.array(ids)[test] for j in range(3)}
records=[]
output={'ids':np.array(ids)[test],'emotion':y[test]}
previous=np.load('results/control_predictions.npz')
for mode,folder in [('original','clean/tokens'),('fixed21','level'),('fixed26','level26')]:
    zs=[np.load(f'cache/{folder}/{s}.npy') for s in ids]
    G=0
    for i in range(1,9):
        G=G+histogram([z[i-1] for z in zs])
        if i not in (1,3,8):
            continue
        name='C1' if i==1 else f'C1-{i}'
        pred=predict(G/i,y,~test,test)
        if mode=='original':
            lookup=dict(zip(previous['ids'],previous['matched48_'+name]))
            assert list(pred)==[lookup[s] for s in output['ids']]
        output[mode+'_'+name]=pred
        records.append([mode,name,(pred==y[test]).sum(),f1_score(y[test],pred,average='macro')])
for name in ['C1','C1-3','C1-8']:
    a=output['original_'+name]==y[test]
    b=output['fixed26_'+name]==y[test]
    print(name,'lost',sum(a&~b),'gained',sum(~a&b))
with open('results/paired.csv','w',newline='') as f:
    csv.writer(f).writerows([['mode','features','correct_of_48','macro_f1'],*records])
with open('results/paired_predictions.csv','w',newline='') as f:
    csv.writer(f).writerows([list(output),*zip(*output.values())])
