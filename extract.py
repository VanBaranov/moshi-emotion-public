"""Encode complete RAVDESS speech files with frozen Mimi."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import rustymimi
import sphn

OUT = Path("cache/clean/tokens")
SHA = "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50"

def encode(weights, path):
    dest = OUT / (path.stem + ".npy")
    if dest.exists():
        return
    with path.open("rb") as f:
        header = f.read(8)
    if header[:4] != b"RIFF" or path.stat().st_size != int.from_bytes(header[4:], "little")+8:
        raise ValueError(f"Incomplete WAV: {path}")
    x, sr = sphn.read(str(path), sample_rate=24000)
    x = x.mean(axis=0, keepdims=True)
    m = rustymimi.Tokenizer(weights, num_codebooks=8)
    z = m.encode(x[None,:,:])
    assert sr == 24000 and z.shape[:2] == (1,8) and z.max() < 2048
    assert abs(z.shape[2]-x.shape[-1]/1920) < 2
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, z[0].astype("uint16"))
    tmp.replace(dest)

def model(weights):
    with open(weights, "rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest() == SHA
    OUT.mkdir(exist_ok=True, parents=True)
    return weights

if __name__ == "__main__":
    root, weights = sys.argv[1:3]
    files = sorted(Path(root).glob("Actor_*/03-01-*.wav"))
    assert len(files) == 1440
    m = model(weights)
    for path in files:
        encode(m, path)
