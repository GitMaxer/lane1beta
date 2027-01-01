from pathlib import Path
import json,hashlib,sys
here=Path(__file__).parent;m=json.loads((here/'FIT_CAL_PARTS.json').read_text());rows=[]
for p in m['parts']:
 b=(here/p['path']).read_bytes()
 if len(b)!=p['bytes']or hashlib.sha256(b).hexdigest()!=p['sha256']:raise ValueError('bad row')
 rows.append(json.loads(b))
b=(json.dumps(rows,indent=2)+'\n').encode()
if len(b)!=m['original_bytes']or hashlib.sha256(b).hexdigest()!=m['original_sha256']:raise ValueError('bad reconstructed data')
Path(sys.argv[1]).write_bytes(b)
