"""Publish only the first two chronological teacher positions, plus archive digests."""
import argparse,gzip,hashlib,json
from pathlib import Path
def hash_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return dict(name=path.name,bytes=path.stat().st_size,sha256=h.hexdigest())
def export(raw,out,initial,control,capture):
    src=hashlib.sha256();n=0;selected=[]
    with gzip.open(raw,'rb')as f:
        for line in f:
            src.update(line);n+=1
            if n<=2:selected.append(line)
    if n!=48:raise ValueError('incomplete capture')
    with (out/'teacher_samples.jsonl.gz').open('wb')as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='')as z:
            for a in selected:z.write(a)
    m=dict(full_archive=hash_file(raw),full_uncompressed_sha256=src.hexdigest(),full_rows=n,
        initial_W=hash_file(initial),control=hash_file(control),capture=hash_file(capture),control_waves=hash_file(control.with_suffix('.waves.jsonl')),capture_waves=hash_file(capture.with_suffix('.waves.jsonl')),
        submitted_samples=hash_file(out/'teacher_samples.jsonl.gz'),selection='first two chronological recorded teacher positions (one complete lesson), no outcome selection',
        raw_sample_sha256=[hashlib.sha256(x).hexdigest()for x in selected])
    (out/'ARCHIVE_MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('initial',type=Path);p.add_argument('control',type=Path);p.add_argument('capture',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    export(a.raw,a.out,a.initial,a.control,a.capture)
