"""Re-encode the normal-intensity six-emotion subset at fixed RMS."""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import rustymimi
import sphn
from extract import model
from emotion_experiment.run_experiment import _dbfs

target=int(sys.argv[2])
assert target in (-21,-26)
folder=Path("cache/level" if target==-21 else "cache/level26")

def encode(path):
    x = sphn.read(str(path),sample_rate=24000)[0].mean(0)
    x *= np.float32(10**((target-_dbfs(x))/20))
    # Floating point input, no export to integer WAV or clipping.
    assert abs(_dbfs(x)-target)<.001
    z = rustymimi.Tokenizer(sys.argv[1]).encode(x[None,None,:])[0]
    assert z.shape==np.load('cache/clean/tokens/'+path.stem+'.npy').shape
    np.save(folder/(path.stem+'.npy'),z.astype('uint16'))
    return float(np.max(abs(x)))

if __name__=='__main__':
    model(sys.argv[1])
    paths=sorted(Path('cache/clean').glob('Actor_*/03-01-0[1-6]-01-0[12]-01-*.wav'))
    assert len(paths)==288
    folder.mkdir(exist_ok=True)
    with Pool(4) as pool:
        peaks=pool.map(encode,paths,chunksize=1)
    print('Peak above unity:',sum(a>1 for a in peaks),max(peaks))
