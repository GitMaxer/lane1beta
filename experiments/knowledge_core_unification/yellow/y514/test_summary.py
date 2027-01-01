import json
from pathlib import Path
def test_actual_scope():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert d['physical_ticks']==516 and d['route_ticks']==323 and d['tail_ticks']==149
 assert all(v['qualified']==12 and v['max_inverse_delta']==0 for v in s.values()) and sum(v['branch_inverses'] for v in s.values())==135
 assert s['frozen_stock']['physical_ticks']==136 and all(s[m]['physical_ticks']==112 and s[m]['tonic_units']==463 for m in ('frozen','adaptive','lag'))
 assert s['adaptive']['updates']==33 and s['lag']['updates']==21 and s['frozen']['updates']==0
 assert d['adaptive_vs_frozen_weight_differences']==4 and d['adaptive_vs_frozen_posterior_differences']==22 and d['adaptive_vs_frozen_decision_differences']==0
 assert d['strict_frozen']==d['strict_lag']==12
