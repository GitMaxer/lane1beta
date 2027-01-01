import json
from pathlib import Path
P=Path(__file__).parent
def test_actual_equal_window():
 r=[json.loads((P/f'{s}.audit.json').read_text()) for s in (28301,28303,28307)]
 assert [x['status'] for x in r]==['complete','old_fit_refused','complete']
 assert sum(x['committed'] for x in r)==508 and sum(x['speculative'] for x in r)==62
 a=[s for d in r for s in d['sources']];assert len(a)==4
 assert all(all(s['comparison'].values()) for s in a)
 assert all(all(v['physical']==16 and v['same_prior_route'] for v in s['arms'].values()) for s in a)
 assert sum(s['arms']['preview_stock']['route'] for s in a)==21 and sum(s['arms']['preview_active']['route'] for s in a)==11
 load=[sum(s['arms']['preview_active']['physiology']['effective_load_sum'])-sum(s['arms']['preview_stock']['physiology']['effective_load_sum']) for s in a];assert sum(x<0 for x in load)==2 and sum(x>0 for x in load)==2
