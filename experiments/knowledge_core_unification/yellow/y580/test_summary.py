import json
from pathlib import Path

def test_exact_native_replay_summary():
    d=json.loads(Path(__file__).with_name('summary.json').read_text())
    assert tuple(o['seed'] for o in d['owners'])==(28451,28453,28457)
    assert d['committed']==298 and d['speculative']==248 and d['previous_speculative']==266 and d['physical_computations']==546
    assert d['actual_selected_physical_exact']==118 and d['complete_raw_with_owner_scope_exact']==90
    assert d['old_arms_qualified']==d['new_arms_qualified']==6 and d['shams_qualified']==0
    assert sum(o['speculative'] for o in d['owners'])==248
    for o in d['owners']:
        for name,a in o['arms'].items():
            assert a['old_committed']==a['new_committed']==a['actual_selected_physical_exact']
            assert a['qualified']==(name!='joint_sham')
            assert a['new_speculative']<=a['old_speculative']
    # Deliberately do not claim a wall-clock improvement under unmatched load.
    assert d['new_wall']>d['old_wall']
