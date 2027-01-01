import json
from pathlib import Path
P=Path(__file__).parent
def test_actual():
 r=[json.loads((P/f'{s}.audit.json').read_text()) for s in (28301,28303,28307)]
 assert [x['status'] for x in r]==['complete','old_fit_refused','complete']
 assert sum(x['committed'] for x in r)==399 and sum(x['speculative'] for x in r)==121
 for s in [x for a in r for x in a['sources']]:
  a,b=(s['representations'][k] for k in ('common','geometry'))
  for k in ('preview_stock','preview_active'):
   assert a['arms'][k]['field']==b['arms'][k]['field']=='qualified_support_assisted'
   assert a['arms'][k]['committed']==b['arms'][k]['committed'] and a['arms'][k]['speculative']==b['arms'][k]['speculative']
  assert a['arms']['preview_reverse']['field']==b['arms']['preview_reverse']['field']=='refused'
