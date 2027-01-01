"""Lossless transparent structured JSON parts; each file <=400KB.
The raw benchmark's JSON newline and insertion order are preserved exactly.
"""
import json,hashlib
from pathlib import Path
LIMIT=380_000

def encoded(obj):return json.dumps(obj,ensure_ascii=True,separators=(',',':')).encode('ascii')
def chunks(path,obj):
    row=[path,obj]
    if len(encoded(row))<=100_000:
        yield row
    elif isinstance(obj,dict):
        for k,v in obj.items():yield from chunks(path+[k],v)
    else:raise ValueError("unexpected oversized leaf")
def reconstruct(parts):
    root={}
    for part in parts:
        for path,val in part:
            current=root
            if not path:
                assert not root
                root=val
                continue
            for key in path[:-1]:current=current.setdefault(key,{})
            assert path[-1] not in current
            current[path[-1]]=val
    return root
def split(directory):
    manifest={}
    for p in sorted(directory.glob('final*.json'))+sorted(directory.glob('locked*.json')):
        raw=p.read_bytes();obj=json.loads(raw);rows=[];files=[];n=2
        for row in chunks([],obj):
            size=len(encoded(row))+1
            if rows and n+size>LIMIT:
                f=p.stem+'_part%02d.json'%len(files);b=encoded(rows)+b'\n';(directory/f).write_bytes(b);files.append(f);rows=[];n=2
            rows.append(row);n+=size
        if rows:
            f=p.stem+'_part%02d.json'%len(files);(directory/f).write_bytes(encoded(rows)+b'\n');files.append(f)
        rec=reconstruct([json.loads((directory/f).read_bytes())for f in files])
        assert (json.dumps(rec)+'\n').encode()==raw,"original raw serialization mismatch"
        manifest[p.name]={'parts':files,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    (directory/'records_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def load(directory):
    m=json.loads((directory/'records_manifest.json').read_text())
    for name,row in m.items():
        parts=[]
        for f in row['parts']:
            raw=(directory/f).read_bytes();assert len(raw)<=400_000;parts.append(json.loads(raw))
        result=reconstruct(parts);b=(json.dumps(result)+'\n').encode()
        assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']
        yield result
if __name__=='__main__':
    split(Path(__file__).parent)
