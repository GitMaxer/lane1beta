"""Reconstruct original benchmark world JSON exactly from selected bounded parts."""
import json,hashlib
from pathlib import Path
for p in sorted(Path('evidence').glob('world-*-part0.json')):
 a=json.loads(p.read_bytes());b=json.loads(Path(str(p).replace('-part0','-part1')).read_bytes());assert a['full_sha256']==b['full_sha256'] and a['header']==b['header'];w=a['header']|dict(phases=a['phases']+b['phases']);raw=json.dumps(w,indent=1,sort_keys=True).encode();assert hashlib.sha256(raw).hexdigest()==a['full_sha256'];Path(a['filename']).write_bytes(raw)
