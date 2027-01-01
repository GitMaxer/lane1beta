import json
from pathlib import Path
def test_actual_scope():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert d['physical_ticks']==812 and d['route_ticks']==552 and d['tail_ticks']==216
 assert s['passive_stock']['qualified']==8 and s['passive_stock']['physical_ticks']==336
 assert s['history_stock']['qualified']==12 and s['history_stock']['physical_ticks']==112 and s['history_stock']['actual_event_proposals']==s['history_stock']['proposals']==34
 assert s['active']['qualified']==s['tonic_sham']['qualified']==12 and s['no_drive']['shadow_complete']==12
 assert all(v['tonic_units']==0 and v['max_branch_inverse_delta']==0 for v in s.values()) and sum(v['actual_branch_inverses'] for v in s.values())==118
 assert d['strict_active_sham']==d['strict_active_history_stock']==12
