import json
from pathlib import Path
def test_actual_event_rank():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28621,28623,28627]
 assert x['committed']==472 and x['speculative']==12
 assert x['attempted_current_nominal_candidates']==12 and x['actual_candidate_qualifications']==4
 p=x['policies']
 assert [p[k]['qualified_actual'] for k in ('event','gibbs','markov','original','minimum_mass')]==[3,2,2,1,0]
 assert p['event']['observed']==10
 assert p['gibbs']==p['markov']
 assert all(r['policies']['event']['qualified_actual'] for r in x['owners'])
 assert not x['physical_authority'] and not x['production_activation']
