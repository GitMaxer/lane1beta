import json
from pathlib import Path
P=Path(__file__).parent
def test_actual():
 r=[json.loads((P/f'{s}.audit.json').read_text()) for s in (28311,28313,28317)]
 assert [x['status'] for x in r]==['complete','complete','FIT_solver_refused']
 assert sum(x['committed'] for x in r)==393 and sum(x['speculative'] for x in r)==129
 for s in [a for d in r for a in d['sources']]:
  rp=s['representations'];assert set(rp)=={'common','width_only','whole'}
  for k in ('preview_stock','preview_active'):
   assert all(v['arms'][k]['field']=='qualified_support_assisted' for v in rp.values())
   assert len({v['arms'][k]['committed'] for v in rp.values()})==1
  assert all(v['arms']['preview_reverse']['field']=='refused' for v in rp.values())
 assert sum(z['old_splits']-z['splits'] for d in r for s in d['sources'] for z in s['geometry'])==2
