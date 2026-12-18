"""Verify the Zenodo release and ensure all extracted files match its CRCs."""
import hashlib
from pathlib import Path
import zipfile
import zlib

archive = Path('cache/full.zip')
with archive.open('rb') as f:
    assert hashlib.file_digest(f,'md5').hexdigest()=='bc696df654c87fed845eb13823edef8a'
with zipfile.ZipFile(archive) as z:
    files = [p for p in z.infolist() if p.filename.endswith('.wav')]
    assert len(files)==1440
    for p in files:
        dest = Path('cache/clean')/p.filename
        assert zlib.crc32(dest.read_bytes())==p.CRC, p.filename
print('Verified original archive and 1440 WAVs')
