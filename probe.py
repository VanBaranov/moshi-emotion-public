"""Linear ridge probes. All scores are out-of-fold predictions."""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, normalize

def histogram(tokens):
    # Token indices are categories. Never average their numerical IDs.
    row = np.repeat(np.arange(len(tokens)), [len(x) for x in tokens])
    col = np.concatenate(tokens)
    counts = csr_matrix((np.ones(len(row)), (row,col)), shape=(len(tokens),2048))
    x = normalize(counts)
    return (x @ x.T).toarray()

def predict(K, y, train, test):
    # Equivalent to linear least squares with L2 penalty 1 and free intercept.
    a = K[np.ix_(train,train)]
    b = K[np.ix_(test,train)]
    mu = a.mean(0)
    a -= mu
    b -= mu
    a -= a.mean(1,keepdims=True)
    b -= b.mean(1,keepdims=True)
    labels, index = np.unique(y[train],return_inverse=True)
    Y = np.eye(len(labels))[index]
    prior = Y.mean(0)
    a.flat[::len(a)+1] += 1
    w = solve(a,Y-prior,assume_a='pos',check_finite=False)
    return labels[(b @ w + prior).argmax(1)]

def variants(grams):
    yield 'majority', None
    yield 'random', None
    yield 'MFCC', None
    for i,g in enumerate(grams,1):
        yield f'C{i}',g
    total = sum(grams)
    for k in range(2,9):
        yield f'C1-{k}',sum(grams[:k])/k
    for i,g in enumerate(grams,1):
        yield f'without-C{i}',(total-g)/7

def run(ids, tokens, mfcc):
    emotion, intensity, phrase, actor = np.array([s.split('-') for s in ids],int)[:,[2,3,4,6]].T
    groups = ((actor-1)//2)%4
    tasks = [('emotion',emotion,groups), ('phrase',phrase,groups),
             ('speaker',actor,phrase), ('intensity',intensity,groups)]
    grams = [histogram([z[k] for z in tokens]) for k in range(8)]
    scores = []
    predictions = {}
    for name,K in variants(grams):
        for task,y,folds in tasks:
            # Neutral has no strong intensity. Exclude it from both splits.
            eligible = emotion!=1 if task=='intensity' else np.ones(len(y),bool)
            pred = np.zeros_like(y)
            rng = np.random.default_rng(42)
            for fold in np.unique(folds):
                train = (folds!=fold)&eligible
                test = (folds==fold)&eligible
                assert not set(folds[train]) & set(folds[test])
                if name=='majority':
                    pred[test] = np.bincount(y[train]).argmax()
                elif name=='random':
                    pred[test] = rng.choice(np.unique(y[train]),test.sum())
                else:
                    if name=='MFCC':
                        x = normalize(StandardScaler().fit(mfcc[train]).transform(mfcc))
                        K = x @ x.T
                    pred[test] = predict(K,y,train,test)
            assert np.all(pred[eligible]>0)
            predictions[name+'_'+task] = pred
            truth,guess = y[eligible],pred[eligible]
            scores.append([name,task,len(truth),accuracy_score(truth,guess),
                           f1_score(truth,guess,average='macro')])
    return scores,predictions

if __name__ == '__main__':
    data = np.load('cache/clean/mfcc.npz')
    ids = data['ids']
    assert len(set(ids))==1440 and np.isfinite(data['X']).all()
    tokens = [np.load(f'cache/clean/tokens/{s}.npy') for s in ids]
    assert all(z.shape[0]==8 and z.max()<2048 and z.shape[1]>20 for z in tokens)
    scores,preds = run(ids,tokens,data['X'])
    Path('results').mkdir(exist_ok=True)
    with open('results/probes.csv','w',newline='') as f:
        csv.writer(f).writerows([['features','task','n','accuracy','macro_f1'],*scores])
    np.savez_compressed('results/predictions.npz',ids=ids,**preds)
