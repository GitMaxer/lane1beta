import json
from pathlib import Path
P=Path(__file__).parent
def test_actual_four_real_zones():
 r=[json.loads((P/f'{s}.audit.json').read_text()) for s in (28341,28343,28347)]
 assert all(x['status']=='complete' and x['capacities']==[7,7,7,7] for x in r)
 assert sum(x['committed'] for x in r)==123 and sum(x['speculative'] for x in r)==51
 a=[s for x in r for s in x['sources']];assert len(a)==6
 assert all(s['arms']['correct']['field']=='qualified_support_assisted' and s['arms']['sham']['field']=='refused' and all(s['paired'].values()) for s in a)
 assert sum(s['arms']['correct']['evidence_zones']==[0,1,2,3] for s in a)==3
 assert max(s['arms']['correct']['max_error'] for s in a)<1.5e-5
 assert sum(s['arms']['correct']['committed'] for s in a)==13 and sum(s['stock_control']['ticks'] for s in a)==13
