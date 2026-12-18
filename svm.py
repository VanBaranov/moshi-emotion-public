"""Nonlinear emotion control, identical actor folds and fixed SVM settings."""
import csv
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, normalize
from probe import histogram

data = np.load('cache/clean/mfcc.npz')
ids = data['ids']
meta = np.array([s.split('-') for s in ids],int)
y = meta[:,2]
groups = ((meta[:,6]-1)//2)%4
z = [np.load(f'cache/clean/tokens/{s}.npy') for s in ids]
G = sum(histogram([a[i] for a in z]) for i in range(8))/8
rows = []
for name in ['MFCC','C1-8']:
    pred = np.zeros_like(y)
    for fold in range(4):
        test = groups==fold
        train = ~test
        if name=='MFCC':
            x = normalize(StandardScaler().fit(data['X'][train]).transform(data['X']))
            gram = x @ x.T
        else:
            gram = G
        # Both sets of vectors have unit norm, gamma=1, C=1.
        K = np.exp(-np.maximum(0,2-2*gram))
        model = SVC(kernel='precomputed',C=1).fit(K[np.ix_(train,train)], y[train])
        pred[test] = model.predict(K[np.ix_(test,train)])
    rows.append([name,accuracy_score(y,pred),f1_score(y,pred,average='macro')])
with open('results/svm.csv','w',newline='') as f:
    csv.writer(f).writerows([['features','accuracy','macro_f1'],*rows])
