"""Reconstruct original exact world JSON from bounded transparent phase parts."""
from pathlib import Path
import json,hashlib
for p in sorted(Path('evidence').glob('world-*-part0.json')):
 a=json.loads(p.read_bytes());parts=[a]+[json.loads(Path(str(p).replace('-part0',f'-part{i}')).read_bytes()) for i in range(1,a['parts_total'])]
 assert all(x['full_sha256']==a['full_sha256'] and x['header']==a['header'] and x['parts_total']==a['parts_total'] for x in parts)
 w=a['header']|dict(phases=[phase for x in parts for phase in x['phases']]);raw=json.dumps(w,indent=1,sort_keys=True).encode();assert hashlib.sha256(raw).hexdigest()==a['full_sha256'];Path(a['filename']).write_bytes(raw)
