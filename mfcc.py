"""20 log-mel cepstra, temporal means and standard deviations."""
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import dct

def features(path):
    rate, x = wavfile.read(path)
    assert rate == 48000
    x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = resample_poly(x, 1, 2)
    x /= max(np.max(abs(x)), 1e-10)
    windows = np.lib.stride_tricks.sliding_window_view(x,600)[::240]
    power = abs(np.fft.rfft(windows*np.hanning(600),1024))**2
    edges = 700*np.expm1(np.linspace(0,np.log1p(12000/700),42))[:,None]
    hz = np.fft.rfftfreq(1024,1/24000)
    left = (hz-edges[:-2])/(edges[1:-1]-edges[:-2])
    right = (edges[2:]-hz)/(edges[2:]-edges[1:-1])
    mel = power @ np.maximum(0,np.minimum(left,right)).T
    c = dct(np.log(mel+1e-10),norm='ortho')[:,:20]
    return np.r_[c.mean(0), c.std(0)]

files = sorted(Path(sys.argv[1]).glob('Actor_*/03-01-*.wav'))
assert len(files)==1440
np.savez('cache/clean/mfcc.npz', ids=[p.stem for p in files], X=np.stack([features(p) for p in files]))
