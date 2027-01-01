from pathlib import Path
import json,hashlib,sys
here=Path(__file__).parent;m=json.loads((here/'NATIVE_PARTS_0903.json').read_text());out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 b=(here/p['path']).read_bytes()
 if len(b)!=p['bytes']or hashlib.sha256(b).hexdigest()!=p['sha256']:raise ValueError('bad transparent section')
 return json.loads(b)
for name,c in m.items():
 x=read(c['meta']);x[c['key']]=[r for p in c['parts']for r in read(p)];b=(json.dumps(x,indent=2,sort_keys=True)+'\n').encode()
 if len(b)!=c['original_bytes']or hashlib.sha256(b).hexdigest()!=c['original_sha256']:raise ValueError('bad reconstructed original')
 (out/name).write_bytes(b)
