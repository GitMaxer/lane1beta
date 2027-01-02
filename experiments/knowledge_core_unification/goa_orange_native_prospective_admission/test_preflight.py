"""Static stock controls and exact positive archive boundary."""
import json,os
from pathlib import Path
import pytest
from experiments.knowledge_core_unification.goa_orange_native_prospective_admission.preflight import (
    stock_plan,review,checked,ARCHIVE_PINS,
)

HERE=Path(__file__).parent
REPO=HERE.parents[2]


def test_stock_available_controls_but_no_admitted_current_fixture():
    x=json.loads((HERE/'RESULTS.json').read_text())
    assert stock_plan(REPO)==x['stock_available']
    assert all(x['stock_available'].values())
    assert x['p390']['old_retention']['revise']['retained']==15
    assert x['p390']['positive_source_bridge'] and x['p390']['pre_ca3_query_hook'] and not x['p390']['stock_post_ca3_acquired_lease']
    assert x['p347']['retention_gate'] and not x['p347']['current_live_owner']
    # False records lack of independent *current* evidence; not a claim
    # historical source acquisition or a functional stock port is absent.
    assert not any(x['prerequisites'].values())
    assert x['status']=='not_admitted_preflight' and x['new_physical_ticks']==0
    assert not any(x[k]for k in ('source_authority','execution_permitted','semantic_witness'))


def test_exact_p390_p347_and_nkb3_archive_optional(tmp_path):
    directory=os.environ.get('N40_ARCHIVE_DIR')
    if not directory:pytest.skip('set N40_ARCHIVE_DIR to exact pinned archive excerpts')
    assert review(directory,REPO)==json.loads((HERE/'RESULTS.json').read_text())
    for name in ARCHIVE_PINS:(tmp_path/name).write_bytes((Path(directory)/name).read_bytes())
    first=next(iter(ARCHIVE_PINS));(tmp_path/first).write_bytes((tmp_path/first).read_bytes()+b'\n')
    with pytest.raises(ValueError):checked(tmp_path,ARCHIVE_PINS)
