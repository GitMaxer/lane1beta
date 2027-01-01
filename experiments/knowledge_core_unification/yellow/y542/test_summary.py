import json
from pathlib import Path
P=Path(__file__).parent
def test_actual_scope():
 a=[json.loads((P/f'{s}.audit.json').read_text()) for s in (28223,28227)]
 assert sum(x['committed'] for x in a)==259 and sum(x['speculative'] for x in a)==143
 for r in [x for d in a for x in d['arms']]:
  assert r['old_committed']==r['new_committed']==r['selected_actual_exact']
  assert r['old_mass']==r['new_mass'] and r['new_field']==r['old_field']=='qualified_support_assisted'
