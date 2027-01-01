"""Lossless transparent structured JSON parts, each <=400KB.
Preserves exact original JSON bytes, array order and dictionary key order.
"""
import json,hashlib
from pathlib import Path
LIMIT=380_000
def encoded(obj):return json.dumps(obj,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('ascii')
def chunks(path,obj):
    row=[path,obj]
    if len(encoded(row))<=100_000:yield row
    elif isinstance(obj,dict):
        for k,v in obj.items():yield from chunks(path+[k],v)
    elif isinstance(obj,list):
        for k,v in enumerate(obj):yield from chunks(path+[k],v)
    else:raise ValueError('oversized scalar')
def reconstruct(parts):
    root=None
    for part in parts:
        for path,val in part:
            if not path:
                if root is not None:raise ValueError("duplicate root record")
                root=val;continue
            if root is None:root=[]if type(path[0])is int else{}
            cur=root
            for i,k in enumerate(path):
                last=i==len(path)-1;nextval=val if last else([]if type(path[i+1])is int else{})
                if isinstance(cur,list):
                    if type(k)is not int or not 0<=k<=len(cur):raise ValueError("invalid list path")
                    if k==len(cur):cur.append(nextval)
                    elif last:raise ValueError("duplicate record path")
                    if not last:cur=cur[k]
                else:
                    if type(k)is not str:raise ValueError("invalid object path")
                    if k not in cur:cur[k]=nextval
                    elif last:raise ValueError("duplicate record path")
                    if not last:cur=cur[k]
    return root
def raw_files(directory):
    return [p for p in sorted(directory.glob('*.json'))if p.name.startswith(('final_','locked_','development_','exposed_'))and '_part'not in p.stem and p.stat().st_size]
def split(directory):
    manifest_path=directory/'records_manifest.json';manifest=json.loads(manifest_path.read_text())if manifest_path.exists()else{}
    for p in raw_files(directory):
        if p.stat().st_size<=400_000:continue
        raw=p.read_bytes();obj=json.loads(raw);rows=[];files=[];n=2
        for row in chunks([],obj):
            size=len(encoded(row))+1
            if rows and n+size>LIMIT:
                f=p.stem+'_part%02d.json'%len(files);(directory/f).write_bytes(encoded(rows)+b'\n');files.append(f);rows=[];n=2
            rows.append(row);n+=size
        if rows:
            f=p.stem+'_part%02d.json'%len(files);(directory/f).write_bytes(encoded(rows)+b'\n');files.append(f)
        rec=reconstruct([json.loads((directory/f).read_bytes())for f in files])
        if (json.dumps(rec,allow_nan=False)+'\n').encode()!=raw:raise ValueError("split exact reconstruction mismatch")
        manifest[p.name]={'parts':files,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
def load(directory):
    mp=directory/'records_manifest.json';m=json.loads(mp.read_text())if mp.exists()else{}
    for name,row in m.items():
        parts=[]
        for f in row['parts']:
            raw=(directory/f).read_bytes()
            if len(raw)>400_000:raise ValueError("oversized record part")
            parts.append(json.loads(raw))
        result=reconstruct(parts);b=(json.dumps(result,allow_nan=False)+'\n').encode()
        if len(b)!=row['bytes'] or hashlib.sha256(b).hexdigest()!=row['sha256']:raise ValueError("record reconstruction SHA mismatch")
        yield result
    for p in raw_files(directory):
        if p.name not in m:
            if p.stat().st_size>400_000:raise ValueError("oversized unsplit record")
            yield json.loads(p.read_text())
if __name__=='__main__':split(Path(__file__).parent)
