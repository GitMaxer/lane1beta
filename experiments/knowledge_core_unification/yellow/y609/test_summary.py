import json
from pathlib import Path
def test_actual_feedback_negative():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28641,28643,28647]
 assert x['committed']==1176 and x['speculative']==95 and len(x['owners'])==3
 assert all(r['audited']==r['planned']==8 and r['different_nomination']==r['adaptive_gain']==0 for r in x['owners'])
 assert x['pooled']['adaptive']==x['pooled']['frozen_g']=={'attempted':24,'qualified':13,'route_covered':17}
 assert [x['pooled'][k]['qualified'] for k in ('event','gibbs','markov','original','minimum_mass')]==[14,16,18,11,6]
 assert sum(p['actual_nominal'] for r in x['owners'] for p in r['panels'])==96
 assert sum(p['actual_qualified'] for r in x['owners'] for p in r['panels'])==36
 assert not x['strict_gate'] and not x['physical_authority'] and not x['production_activation']
