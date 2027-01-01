import json
from pathlib import Path
def test_actual_hkb():
 r=json.loads(Path(__file__).with_name('summary.json').read_text())['owners']
 assert sum(x['sources'] for x in r)==sum(x['same_support'] for x in r)==36
 assert sum(x['panels'] for x in r)==sum(x['exact_geometry'] for x in r)==288
 assert sum(x['block_valid'] for x in r)==158 and sum(x['block_lower_improvements'] for x in r)==48 and sum(x['blocked_panels'] for x in r)==144 and sum(x['blocked_baseline_impossible'] for x in r)==130
 assert all(x['all_detached'] and x['max_width_factual_error']<1e-8 for x in r)
