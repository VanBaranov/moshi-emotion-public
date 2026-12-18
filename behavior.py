"""Reanalyse the two sampling runs using only exported trial metrics."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from emotion_experiment.first_look import EMO, omnibus_p

rng = np.random.default_rng(12345)
results = []
for path in sorted(Path('data').glob('*main*.csv')):
    rows = list(csv.DictReader(path.open()))
    speech = [r for r in rows if r['kind']=='speech']
    silence = [r for r in rows if r['kind']=='silence']
    assert (len(speech),len(silence)) == (144,20)
    lookup = {(int(r['actor']),int(r['statement']),r['emotion'],int(r['seed'])):r for r in speech}
    def cube(field):
        return np.array([[[float(lookup[a,s,e,j][field]) for j in range(3)]
                          for e in EMO] for a in range(1,5) for s in (1,2)])
    x = cube('p_speak_pw_mean')
    rms = cube('stim_rms_dbfs').mean(2)
    means = x.mean(2)
    _,p = omnibus_p(means,rng)
    rho = spearmanr(rms.ravel(),means.ravel()).statistic if np.ptp(rms) else None
    def replies(trials):
        return sum(r['responded_win']=='True' for r in trials)
    results.append([path.stem,replies(speech),replies(silence),rho,p,min(1,p*10),
                    *means.mean(0)])
    print(results[-1])
with open('results/behavior.csv','w',newline='') as f:
    csv.writer(f).writerows([['run','speech_144','silence_20','rho','p','bonferroni_10',*EMO],*results])
