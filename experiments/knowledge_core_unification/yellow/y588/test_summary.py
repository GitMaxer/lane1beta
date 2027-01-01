import json
from pathlib import Path

def test_actual_prefix_safety_only():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert d['seed']==28471 and d['status']=='complete'
    assert (d['committed'],d['speculative'],d['partial_attempts'])==(154,140,94)
    assert d['full_shadow_controls']==94 and d['full_router_receipts']==234 and d['actual_raw_parity']==94 and d['candidate_raw_parity']==46
    assert sum(a['counts']['full_router_receipts'] for a in d['arms'].values())==234
    assert d['partial_native_seconds']<d['full_shadow_native_seconds']<d['partial_full_guard_seconds'] and not d['optimization_admitted']
