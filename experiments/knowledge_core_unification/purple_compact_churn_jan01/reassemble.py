"""Exact independently inspectable phase tables -> original pretty JSON."""
from pathlib import Path
import json,hashlib
h=lambda b:hashlib.sha256(b).hexdigest()
for rec in json.loads(Path('RESULT_PARTS.json').read_bytes()):
    assert rec['original'] in ('held_22611.json','held_22617.json');rows=[]
    for i,p in enumerate(rec['parts']):
        assert p['name']==f"{rec['original'][:-5]}_phase_{i+1}.json";b=Path(p['name']).read_bytes();assert len(b)==p['bytes']and h(b)==p['sha256'];rows.extend(json.loads(b))
    x={k:rows if k=='phases'else rec['metadata'][k]for k in rec['key_order']};b=(json.dumps(x,indent=2)+'\n').encode();assert len(b)==rec['bytes']and h(b)==rec['sha256'];Path(rec['original']).write_bytes(b);print(rec['original'],h(b))
