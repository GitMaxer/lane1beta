import json
from pathlib import Path
def test_guarded_full_route_optimization_summary():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28651,28653,28657]
 assert x['committed']==564 and x['speculative']==174 and x['partial_attempts']==0
 assert x['full_hash_reference_parity']==911 and x['final_full_hash_reference_parity']==384
 A=x['summary']['A'];B=x['summary']['B']
 assert A['counts']['owner_hash']==524 and B['counts']['owner_hash']==387
 assert A['counts']['snapshot_export']==B['counts']['snapshot_export']==471
 assert A['actual_committed']==B['actual_committed']==192 and A['speculative']==B['speculative']==87
 assert A['fallback']==B['fallback']==0 and B['counts']['reused']==137
 assert all(v>0 for v in x['paired_loop_percent'])
 assert abs(x['loop_total_percent']-100*(1-B['loop_wall_total']/A['loop_wall_total']))<1e-10
