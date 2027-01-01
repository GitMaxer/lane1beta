from pathlib import Path
import json,hashlib,sys
here=Path(__file__).parent;m=json.loads((here/'fitstop-composed-fit-stop-12643-parts.json').read_text());h=lambda b:hashlib.sha256(b).hexdigest()
v=(here/m['meta']['path']).read_bytes()
if h(v)!=m['meta']['sha256']:raise ValueError('bad meta')
x=json.loads(v);x['results']=[]
for p in m['parts']:
 b=(here/p['path']).read_bytes()
 if len(b)!=p['bytes']or h(b)!=p['sha256']:raise ValueError('bad rows')
 x['results'].extend(json.loads(b))
b=(json.dumps(x,indent=2,sort_keys=True)+'\n').encode()
if len(b)!=m['original_bytes']or h(b)!=m['original_sha256']:raise ValueError('bad original')
Path(sys.argv[1]).write_bytes(b)
