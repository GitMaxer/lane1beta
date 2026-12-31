"""Split exact dictionary receipt archive with per-part and raw integrity."""
import argparse,hashlib,json
from pathlib import Path
from .codec import encode,decode,MAX_CONTAINER
def h(b):return hashlib.sha256(b).hexdigest()
def pack(p):
    p=Path(p);raw=p.read_bytes();blob,meta=encode(raw);parts=[]
    for i in range(0,len(blob),480*1024):
        x=blob[i:i+480*1024];q=p.with_name(p.name+f'.y351.part{i//(480*1024):02d}');q.write_bytes(x);parts.append(dict(name=q.name,bytes=len(x),sha256=h(x)))
    m=dict(format='y351-packed-array-v1',logical_file=p.name,raw_bytes=len(raw),raw_sha256=h(raw),compressed_bytes=len(blob),compressed_sha256=h(blob),parts=parts,codec_stats=meta)
    out=p.with_suffix('.manifest.json');out.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n');return out,m
def restore(manifest,out):
    manifest=Path(manifest);m=json.loads(manifest.read_text())
    if m['format']!='y351-packed-array-v1' or not isinstance(m['parts'],list) or not m['parts'] or int(m['compressed_bytes'])>MAX_CONTAINER:raise ValueError('manifest format')
    parts=[];names=set()
    for x in m['parts']:
        n=x['name']
        if not isinstance(n,str) or Path(n).name!=n or n in names:raise ValueError('unsafe/duplicate path')
        names.add(n);b=(manifest.parent/n).read_bytes()
        if len(b)!=x['bytes'] or len(b)>480*1024 or h(b)!=x['sha256']:raise ValueError('part integrity')
        parts.append(b)
        if sum(map(len,parts))>m['compressed_bytes']:raise ValueError('size bounds')
    blob=b''.join(parts)
    if len(blob)!=m['compressed_bytes'] or h(blob)!=m['compressed_sha256']:raise ValueError('archive integrity')
    raw=decode(blob)
    if len(raw)!=m['raw_bytes'] or h(raw)!=m['raw_sha256']:raise ValueError('raw integrity')
    p=Path(out);p.write_bytes(raw);return m
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True);a=sub.add_parser('pack');a.add_argument('input',type=Path);b=sub.add_parser('restore');b.add_argument('manifest',type=Path);b.add_argument('--out',type=Path,required=True);v=p.parse_args()
    if v.mode=='pack':
        path,m=pack(v.input);print(path,m['raw_bytes'],m['compressed_bytes'],m['raw_sha256'],len(m['parts']))
    else:restore(v.manifest,v.out)
if __name__=='__main__':main()
