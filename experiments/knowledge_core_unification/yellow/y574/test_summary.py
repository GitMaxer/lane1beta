import json
from pathlib import Path
from fractions import Fraction as F
def test_actual_edge_candidate_cohort():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert a['committed']==298 and a['speculative']==266 and [x['seed'] for x in a['owners']]==[28451,28453,28457]
 s,b,h=(a['aggregate'][k] for k in ('joint_stock','joint_adaptive','joint_sham'))
 assert s['qualified']==b['qualified']==3 and s['support']==b['support']==h['support']==46 and h['qualified']==0
 assert s['committed']==b['committed']==28 and s['tonic_units']==2528 and b['tonic_units']==2527
 assert s['speculative']==57 and b['speculative']==71
 assert s['mass']==b['mass']==h['mass']
 assert sum(F(*v) for v in b['edge_spent'])==F(16222678535,2147483648)
 p=b['pair_outcomes'];assert p['exact_matched']==11 and p['boost_only']==p['stock_only']==0 and p['boost_tonic_lower']==1
