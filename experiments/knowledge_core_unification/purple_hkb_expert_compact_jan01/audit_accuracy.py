"""Read-only evaluation of candidate labels from existing held marker fixture; no retuning."""
import json
from pathlib import Path
from panel import create
from bench17 import TRIALS
from experiments.knowledge_core_unification.hkb.contract import encode,require
from factor import sha
out=[]
for seed in TRIALS:
 w=create(seed,'held');rows=[]
 for f in ('context','role'):
  for kind in ('clean','noisy','partial','mixed','unknown'):rows.extend([r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']==kind][:2])
 source=json.loads(Path(f'world-{seed}.json').read_bytes());d=[]
 for phase in source['phases']:
  checks=[];right=wrong=abstain=0
  for x in phase['proofs']:
   r=rows[x['index']];require(sha(r['pins'])==sha(x['marker_pins']),'held marker digest mismatch');z=x['winner'];good=z is not None and z==r['label'];right+=int(good);wrong+=int(z is not None and not good);abstain+=int(z is None);checks.append(dict(index=x['index'],expected=r['label'],winner=z,status=x['status'],proof_sha=x['proof_sha']))
  d.append(dict(size=phase['size'],right=right,wrong=wrong,abstain=abstain,known=sum(r['label'] is not None for r in rows),checks=checks))
 out.append(dict(seed=seed,phases=d))
Path('accuracy-audit.json').write_bytes(encode(out));print([(w['seed'],[(p['size'],p['right'],p['wrong'],p['abstain']) for p in w['phases']]) for w in out])
