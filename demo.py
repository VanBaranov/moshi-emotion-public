"""Generate local, peak-matched listening examples from one RAVDESS clip."""
import sys
import wave
from pathlib import Path
import numpy as np
import rustymimi
import sphn

root,weights = sys.argv[1:3]
clip = '03-01-05-01-01-01-01'
x,_ = sphn.read(str(Path(root)/'Actor_01'/(clip+'.wav')),sample_rate=24000)
z = np.load(f'cache/clean/tokens/{clip}.npy').astype('uint32')[None]
Path('audio').mkdir(exist_ok=True)
def save(name,x):
    assert np.isfinite(x).all() and np.std(x)>1e-6
    pcm = (x*29000/np.max(abs(x))).astype('<i2')
    with wave.open(f'audio/{name}.wav','wb') as f:
        f.setparams((1,2,24000,0,'NONE','not compressed'))
        f.writeframes(pcm.tobytes())
    print(name,len(pcm)/24000,pcm.std())
save('original', x.mean(0))
for k in (1,2,4,8):
    codec = rustymimi.Tokenizer(weights,num_codebooks=k)
    save(f'C1-{k}',codec.decode(z[:,:k].copy()).ravel()[:x.shape[1]])
