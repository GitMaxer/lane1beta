"""Reconstruct an exact archived native JSON receipt from verified zlib parts."""
import argparse,hashlib,json,zlib
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    m=json.loads(a.manifest.read_text())
    if m['format']!='zlib-split-v1':raise ValueError('format')
    chunks=[]
    for q in m['parts']:
        name=Path(q['name'])
        if name.name!=str(name):raise ValueError('unsafe chunk path')
        b=(a.manifest.parent/name).read_bytes()
        if len(b)!=q['bytes'] or hashlib.sha256(b).hexdigest()!=q['sha256']:raise ValueError('chunk checksum')
        chunks.append(b)
    z=b''.join(chunks)
    if len(z)!=m['compressed_bytes'] or hashlib.sha256(z).hexdigest()!=m['compressed_sha256']:raise ValueError('compressed checksum')
    d=zlib.decompressobj();raw=d.decompress(z,m['raw_bytes']+1)
    if not d.eof or d.unconsumed_tail or d.unused_data or len(raw)!=m['raw_bytes'] or hashlib.sha256(raw).hexdigest()!=m['raw_sha256']:raise ValueError('raw checksum')
    if a.out.exists():raise ValueError('output already exists; choose another path')
    a.out.write_bytes(raw)
if __name__=='__main__':main()
