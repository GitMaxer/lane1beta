import json
from pathlib import Path
from fractions import Fraction as F
def test_actual_joint_tonic_cohort():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in a]==[28401,28403,28407] and all(r['prep_weight_equal'] for r in a)
 assert sum(r['committed'] for r in a)==396 and sum(r['speculative'] for r in a)==341
 s=[v for r in a for v in r['sources']];assert len(s)==6
 u=[r['arms']['stock'] for r in s];v=[r['arms']['joint'] for r in s];w=[r['arms']['joint_sham'] for r in s]
 assert all(r['field']=='qualified_support_assisted' for r in u+v) and all(r['field']=='refused' for r in w)
 assert sum(r['committed'] for r in u)==97 and sum(r['committed'] for r in v)==38
 assert sum(r['speculative'] for r in u)==174 and sum(r['speculative'] for r in v)==76
 assert all(F(*a['mass'])==F(*b['mass']) for a,b in zip(u,v))
 assert sum(r['tonic_units'] for r in v)==3397
 assert sum(r['joint_sham_matched']['same_window'] for r in s)==5
 assert sum(r['joint_sham_matched']['same_tonic'] for r in s)==4
