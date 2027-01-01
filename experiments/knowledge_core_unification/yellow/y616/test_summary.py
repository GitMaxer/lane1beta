import json
from pathlib import Path
def test_prospective_actual_paired_alternatives():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28681,28683,28687]
 assert x['committed']==1188 and x['speculative']==116
 assert x['owner_gains']==[1,3,0] and x['strict_prospective_gate']
 assert x['primary_exact']==24 and x['shared_actual_exact']==20 and x['alternative_success']==4
 assert x['both_success_cost_equal']==18
 A=x['pooled']['single'];B=x['pooled']['double']
 assert A['qualified']==18 and B['qualified']==22 and A['observed']==59 and B['observed']==74
 assert A['actual_no_drive']==6 and B['actual_no_drive']==2
 assert A['speculative']==54 and B['speculative']==62
 assert not x['physical_authority'] and not x['production_activation']
