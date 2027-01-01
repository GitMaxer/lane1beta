"""Transparent compact per-world candidate/path table; full raw evidence reproducible."""
import json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
from panel import SPLITS
from stress import HELD
PHASES=('initial','context_conflict','role_partial','context_missing')
for seed in SPLITS['held']:
 symbols=[None];sid={None:0};defdummy=0
 def intern(v):
  x=None if v is None else encode(v).decode()
  if x not in sid:sid[x]=len(symbols);symbols.append(v)
  return sid[x]
 inputs=[];raw_sha={};phase_summary=[];decisions=[];method_order=None
 for dom in HELD:
  path=Path(f'held-{seed}-base-{dom}.json');raw_sha[path.name]=sha256(path.read_bytes()).hexdigest()
  for r in json.loads(path.read_bytes())['inputs']:inputs.append([r['index'],intern(r['factor']),intern(dom),intern(r['kind']),intern(r['label']),sha256(encode([r['field'],r['pins'],r['key']])).hexdigest()])
 for phase in PHASES:
  path=Path(f'held-{seed}-{phase}-source.json');source=json.loads(path.read_bytes());raw_sha[path.name]=sha256(path.read_bytes()).hexdigest();phase_summary.append(source)
  for dom in HELD:
   path=Path(f'held-{seed}-{phase}-{dom}.json');data=json.loads(path.read_bytes());raw_sha[path.name]=sha256(path.read_bytes()).hexdigest();methods=sorted(data['results'][0]['methods']);assert method_order is None or method_order==methods;method_order=methods
   # Candidate identities/statuses exact; score arrays reproducible from full source and locked policy.
   scores=[[r['index'],*[ [intern(r['methods'][n]['winner']),intern(r['methods'][n]['status'])] for n in methods]] for r in data['results']]
   pairs=[[r['context'],r['role'],intern(r['expected']),*[intern(r['methods'][n]['hkb']) for n in methods]] for r in data['pairs']]
   decisions.append(dict(phase=phase,domain=dom,score_rows=scores,composition_rows=pairs,exact_score_digest=sha256(encode([[r['index'],[r['methods'][n]['exact_score_sha'] for n in methods]] for r in data['results']])).hexdigest()))
 obj=dict(seed=seed,methods=method_order,symbols=symbols,input_columns=['index','factor','domain','kind','label','field_pin_key_sha'],input_rows=sorted(inputs),score_row_columns=['index','(winner,status) per ordered method'],composition_row_columns=['context_input','role_input','expected_address','selected_address per ordered method'],decisions=decisions,phase_sources=phase_summary,raw_sha256=raw_sha)
 raw=encode(obj);assert len(raw)<500000,len(raw);Path(f'compact-{seed}.json').write_bytes(raw)
