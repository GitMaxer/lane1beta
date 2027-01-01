"""Reconstruct exact original readable JSON panels from separately inspectable worlds."""
from pathlib import Path
import json,hashlib
h=lambda b:hashlib.sha256(b).hexdigest()
for rec in json.loads(Path('RESULT_PARTS.json').read_bytes()):
    if rec['original'] not in ('results.json','results_eager_scipy.json'):raise ValueError('unexpected original')
    worlds=[]
    for i,p in enumerate(rec['parts']):
        if p['name']!=f"{rec['original'][:-5]}_world_{i+1}.json":raise ValueError('world part')
        b=Path(p['name']).read_bytes();assert len(b)==p['bytes']and h(b)==p['sha256'];worlds.append(json.loads(b))
    b=(json.dumps(worlds,indent=2)+'\n').encode();assert len(b)==rec['bytes']and h(b)==rec['sha256'];Path(rec['original']).write_bytes(b);print(rec['original'],h(b))
