"""Static source/archived receipt diagnostic; no native execution."""
import json,os
from pathlib import Path
import pytest
from experiments.knowledge_core_unification.goa_orange_yellow_active_boundary.audit import (
    checked_files,native_contract,review,NATIVE_PINS,YELLOW_PINS,
)

HERE=Path(__file__).parent
REPO=HERE.parents[2]


def test_frozen_archive_summary_and_stock_source_boundary():
    x=json.loads((HERE/'RESULTS.json').read_text())
    t=x['totals'];rows=x['rows']
    assert t['owners']==3 and t['acquisitions']==6 and t['actual_ticks']==t['actual_tick_calls']==60
    assert t['actual_frame_captures']==96 and t['eventful']==36 and t['ordered_preflight_role_lanes']==18
    assert t['unique_event_keys']==3 and t['unique_capture_receipts']==6
    assert all(r['actual_lane']=='source'and r['tile']==0 and r['dose']==0 and r['spikes']>0 and r['mesh']>0 for r in rows)
    assert t['positive_dose_selected_lanes']==t['additional_goa_ticks']==x['new_physical_ticks']==0
    assert t['raw_initial_failures']==3 and t['raw_initial_tick_denominator']is None and t['raw_initial_frame_denominator']is None
    assert not any(x[k]for k in ('causal_nonzero_eligible','execution_permitted','semantic_witness','production_association_permitted'))
    assert x['selected_observe_refusal_predicate']=='receipt.lane.dose != 0.0 or receipt.lane.base != receipt.lane.afferent'
    files=checked_files(REPO/'ziwago/memory',NATIVE_PINS)
    assert native_contract(files)==x['native_contract']


def test_pin_guard_refuses_changed_source(tmp_path):
    native=REPO/'ziwago/memory'
    for name in NATIVE_PINS:(tmp_path/name).write_bytes((native/name).read_bytes())
    first=next(iter(NATIVE_PINS));(tmp_path/first).write_bytes((tmp_path/first).read_bytes()+b'\n')
    with pytest.raises(ValueError):checked_files(tmp_path,NATIVE_PINS)


def test_pinned_external_yellow_archive_optional(tmp_path):
    directory=os.environ.get('N38_YELLOW_DIR')
    if not directory:pytest.skip('set N38_YELLOW_DIR to exact pinned read-only GY23 source excerpt directory')
    result=review(directory,REPO/'ziwago/memory')
    assert result==json.loads((HERE/'RESULTS.json').read_text())
    for name in YELLOW_PINS:(tmp_path/name).write_bytes((Path(directory)/name).read_bytes())
    first=next(iter(YELLOW_PINS));(tmp_path/first).write_bytes((tmp_path/first).read_bytes()+b' ')
    with pytest.raises(ValueError):review(tmp_path,REPO/'ziwago/memory')
