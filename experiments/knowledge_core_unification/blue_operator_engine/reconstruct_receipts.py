"""Reassemble byte-identical receipt streams from stage shard manifest."""
import argparse,hashlib,json
from pathlib import Path
def digest(b):return hashlib.sha256(b).hexdigest()
def safe(name):
    if not isinstance(name,str) or not name or Path(name).name!=name or name in ('.','..'):
        raise ValueError('single local filename required')
    return name
def reconstruct(manifest,out):
    manifest=Path(manifest);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    m=json.loads(manifest.read_text())
    for name,spec in m.items():
        name=safe(name);parts=[]
        for part in spec['parts']:
            v=(manifest.parent/safe(part['name'])).read_bytes()
            if len(v)!=part['size'] or digest(v)!=part['sha256']:raise ValueError('invalid shard: '+part['name'])
            parts.append(v)
        b=b''.join(parts)
        if len(b)!=spec['size'] or digest(b)!=spec['sha256']:raise ValueError('invalid reconstructed stream: '+name)
        target=out/name
        if target.exists() and digest(target.read_bytes())!=spec['sha256']:raise FileExistsError(target)
        if not target.exists():target.write_bytes(b)
        print(name,len(b),spec['sha256'])
def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();reconstruct(a.manifest,a.out)
if __name__=='__main__':main()
