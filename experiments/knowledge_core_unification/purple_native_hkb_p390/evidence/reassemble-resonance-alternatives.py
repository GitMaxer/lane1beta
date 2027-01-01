"""Restore original exact transparent experiment bundle from row tables."""
from pathlib import Path
import json,hashlib
h=lambda b:hashlib.sha256(b).hexdigest()
m=json.loads(Path('resonance-alternatives-detached-parts.json').read_bytes());rows=[]
for i,r in enumerate(m['parts']):
    assert r['name']==f'resonance-alternatives-detached-rows-{i+1}.json';b=Path(r['name']).read_bytes();assert len(b)==r['bytes']and h(b)==r['sha256'];rows.extend(json.loads(b))
raw=(json.dumps(m['metadata']|{'rows':rows},indent=2,sort_keys=True)+'\n').encode();assert len(raw)==m['original_bytes']and h(raw)==m['original_sha256'];Path('resonance-alternatives-detached.json').write_bytes(raw);print(h(raw))
