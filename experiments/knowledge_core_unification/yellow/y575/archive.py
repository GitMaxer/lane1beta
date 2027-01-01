"""Retrospective compatibility audit of actual Y553 FIT prefixes only.
No new physical computations, no held-read access or target generation.
Targets taken from independently sealed actual FIT evidence."""
import json,sys,hashlib,collections
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
def audit(path):
 b=path.read_bytes();x=json.loads(b);target={}
 for v in x['evidence']:
  if v['position']==0:
   p=v['phase'];t=v['target']
   if p in target:assert target[p]==t
   target[p]=t
 assert set(target)=={'A','B'}
 counts=collections.Counter()
 for phase,panel in [('initial',x['initial'])]+[(f'round{i}',r['fit']) for i,r in enumerate(x['rounds'])]:
  for a in panel:
   c=a['case'];raw=a['read'];rows=raw['rows'];rr=raw['report']['rows'];assert len(rr)==1
   q=qualified(rows,(target[c['phase']],))
   ok=bool(rr[0]['completed_correct'] and rr[0]['learned_eos'])
   assert q['completed']==ok
   counts['actual_cases']+=1;counts['complete_natural']+=int(ok);counts['physical_rows']+=len(rows)
   counts['qualified_prefix_rows']+=len(q['observations']);counts['excluded_later_or_eventless']+=len(rows)-len(q['observations'])
   counts['corrective_content']+=sum(r['corrective'] and not r['corrective_eos'] for r in q['observations'])
   counts['corrective_eos']+=sum(r['corrective_eos'] for r in q['observations'])
   counts['earned_eos']+=sum(r['earned_eos'] for r in q['observations'])
 return dict(seed=x['seed'],prior_sha=hashlib.sha256(b).hexdigest(),counts=dict(counts),added_native_ticks=0)
if __name__=='__main__':print(json.dumps([audit(Path(p)) for p in sys.argv[1:]],indent=2))
