"""Static incumbent archive comparison, never living source eligibility."""
import json,os
from pathlib import Path
import pytest
from experiments.knowledge_core_unification.goa_orange_native_incumbent_boundary.audit import (
    local_prior,review,checked,ARCHIVE_PINS,
)

HERE=Path(__file__).parent
ROOT=HERE.parent

def test_local_prior_and_frozen_source_compatibility():
    x=json.loads((HERE/'RESULTS.json').read_text())
    assert local_prior(ROOT)==x['local_prior']
    assert x['m466']['sequential_correct']==x['m466']['sequential_attempts']==12
    assert x['m466']['route_changes']==2 and x['m466']['joint_correct']==0 and x['m466']['joint_attempts']==18
    rows=x['racr']['rows']
    assert sum(r['mixed_positive']for r in rows)==12 and sum(r['same_page_positive']for r in rows)==8
    assert all(r['role_fallback']==r['mixed_equal_dose']==r['mixed_spike_difference']==0 for r in rows)
    assert sum(r['receiver_held_rows']for r in rows)==192 and all(r['receiver_held_spike_difference']==r['receiver_held_source_tag_difference']==0 for r in rows)
    assert all(set(r['receiver_correct'].values())=={2}for r in rows)
    compat=json.loads((HERE/'CURRENT_SOURCE_COMPATIBILITY.json').read_text())
    assert len(compat['pins'])==21 and all(p['historical']==p['current']for p in compat['pins'].values())
    assert compat['native_role']['historical']==compat['native_role']['current']
    assert compat['trees']['m466']!=compat['trees']['current']!=compat['trees']['racr']
    assert all(s.startswith('A\t')for s in compat['racr_runtime_diff'])
    assert not any(x[k]for k in ('live_owner_currently_qualified','live_external_nonzero_association','execution_permitted','semantic_witness','new_physical_ticks'))

def test_exact_pinned_historical_artifacts_optional(tmp_path):
    directory=os.environ.get('N39_ARCHIVE_DIR')
    if not directory:pytest.skip('set N39_ARCHIVE_DIR to exact pinned read-only incumbent excerpts')
    x=review(directory,ROOT)
    assert x==json.loads((HERE/'RESULTS.json').read_text())
    for name in ARCHIVE_PINS:(tmp_path/name).write_bytes((Path(directory)/name).read_bytes())
    first=next(iter(ARCHIVE_PINS));(tmp_path/first).write_bytes((tmp_path/first).read_bytes()+b'\n')
    with pytest.raises(ValueError):checked(tmp_path,ARCHIVE_PINS)
