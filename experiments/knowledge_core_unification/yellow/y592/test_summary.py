import json
from pathlib import Path

def test_exact_empty_frontier_actual():
    a=json.loads(Path(__file__).with_name('summary.json').read_text());assert a['seed']==28471 and a['status']=='complete'
    assert (a['actual_committed'],a['prior_speculative'],a['actual_speculative'],a['empty_frontier_skips'],a['partial_attempts'])==(154,140,85,55,0)
    assert (a['actual_raw_parity'],a['candidate_raw_parity'],a['retained_shadow_parity'])==(94,46,39)
    assert a['prior_speculative']-a['actual_speculative']==a['empty_frontier_skips']
