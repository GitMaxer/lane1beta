"""Reassemble transparent structured experiment rows and exact derived summary."""
from pathlib import Path
import json,hashlib,sys,shutil,subprocess
here=Path(__file__).parent;manifest=json.loads((here/'RAW_PARTS.json').read_text());out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def get(x):
 k=x['kind']
 if k=='part':
  b=(here/x['path']).read_bytes()
  if len(b)!=x['bytes'] or hashlib.sha256(b).hexdigest()!=x['sha256']:raise ValueError('bad transparent part')
  return json.loads(b)
 if k=='object':
  small=get(x['small'])
  return {key:small[key]if key in small else get(x['large'][key])for key in x['order']}
 if k=='items':return [get(y)for y in x['items']]
 if k=='chunks':return [v for y in x['parts']for v in get(y)]
 raise ValueError('unknown part kind')
def check(name,b):
 m=manifest[name]
 if len(b)!=m['original_bytes']or hashlib.sha256(b).hexdigest()!=m['original_sha256']:raise ValueError('bad reconstructed original '+name)
for name,item in manifest.items():
 if 'structure'not in item:continue
 b=(json.dumps(get(item['structure']),separators=(',',':'),allow_nan=False)+'\n').encode();check(name,b);(out/name).write_bytes(b)
for pattern in ('width_234*.json','heap_*.json','width_uncertainty.json','collect.py'):
 for p in here.glob(pattern):shutil.copy2(p,out/p.name)
subprocess.run([sys.executable,str(out/'collect.py')],check=True)
check('SUMMARY.json',(out/'SUMMARY.json').read_bytes())
