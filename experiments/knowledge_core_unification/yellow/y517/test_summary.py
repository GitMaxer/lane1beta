import json
from pathlib import Path
def test_actual_scope():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert d['physical_ticks']==1136 and d['base_ticks']==456 and d['route_ticks']==669 and d['tail_ticks']==11
 assert d['trained_admission']['selected'] is None and d['trained_admission']['strict_eligible']==[]
 assert s['passive_stock']['qualified']==0 and s['passive_stock']['proposals']==s['passive_stock']['actual_events']==2
 assert s['history_stock']['qualified']==2 and s['history_stock']['proposals']==20 and s['history_stock']['actual_events']==10 and s['history_stock']['terminal']==2
 assert s['passive_stock']['branch_inverses']+s['history_stock']['branch_inverses']==22 and all(v['max_inverse_delta']==0 for v in s.values())
