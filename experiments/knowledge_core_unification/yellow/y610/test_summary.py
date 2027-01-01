import json
from pathlib import Path
def test_actual_hash_only():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert x['physical_ticks']==108 and x['speculative']==0
 assert x['actual_samples']==9 and x['same_snapshot_ABBA_hash_rows']==36
 assert x['independent_live_serial_boundary_hashes']==18 and x['c_exact_rows']==18 and x['fallback_rows']==0
 assert x['sample_faster']==9 and x['all_paired_directions_faster']==18
 assert abs(x['median_reference']/x['median_proposed']-x['ratio'])<1e-12
 assert len(x['owners'])==3
