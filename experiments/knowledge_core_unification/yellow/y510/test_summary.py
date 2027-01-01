import json
from pathlib import Path
def test_actual_prefix_scope():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert s['physical_old']==1772 and s['physical_new']==428 and s['avoided_actual']==1344 and s['exact_prefix_arms']==48 and s['terminal']==24 and s['positive_controls']==12 and s['shadow_controls']==12 and s['whole_baseline_hash_equal']==2
 assert [o['new_physical_ticks'] for o in d['owners']]==[136,156,136]
 assert all(r['physical_new']==8 and r['prefix']==2 for o in d['owners'] for r in o['rows'] if r['terminal_sha'])
