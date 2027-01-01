import json
from pathlib import Path
P=Path(__file__).parent
def test_actual_causal_and_cost():
 a=json.loads((P/'causal.json').read_text());r=[x['arms']['joint'] for x in a]
 for k in ('candidate_pairs','selected_active','positive_units','stock_zero_to_spike','stock_zero_to_own_mesh','stock_unqualified_to_branch','selected_zero_spike_to_mesh_and_branch'):assert sum(x[k] for x in r)==9
 assert sum(x['matched'] for x in r)==10 and sum(x['unmatched'] for x in r)==0
 s=[v for x in json.loads((P/'cost.json').read_text()) for v in x['source_results']]
 assert len(s)==6 and all(v['same_start'] and v['same_actual_branch_mass'] for v in s)
 u=sum(v['arms']['stock']['all_zone_load_sum'] for v in s);b=sum(v['arms']['joint']['all_zone_load_sum'] for v in s)
 assert abs(u-288.3383169397712)<1e-8 and abs(b-122.76418767869473)<1e-8
