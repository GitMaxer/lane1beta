import torch,pytest
from dataclasses import replace
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.sleep_panel_v31 import fixture
from tools.probes.deep_research.sleep_preview_v34 import preview_current_seeded,execute_selected_current
from tools.probes.deep_research.sleep_preview_panel_v34 import run


def test_native_preview_no_write_rng_and_rederive_before_actual():
    torch.set_num_threads(1);core,journal,_=fixture(853)
    before=data_sha256(core.export_runtime_state())
    r=preview_current_seeded(core,journal,valid_at=1,known_at=2)
    assert data_sha256(core.export_runtime_state())==before
    with pytest.raises(ValueError):preview_current_seeded(core,journal,valid_at=1,known_at=2,adenosine=0.)
    assert data_sha256(core.export_runtime_state())==before
    forged=replace(r,seed_index=(r.seed_index+1)%16)
    with pytest.raises(ValueError,match="derivation mismatch"):
        execute_selected_current(core,journal,forged,expected_sha256=forged.sha256(),chosen=r.current_ids[0])
    assert data_sha256(core.export_runtime_state())==before
    actual=execute_selected_current(core,journal,r,expected_sha256=r.sha256(),chosen=r.current_ids[0])
    assert tuple(actual["selected_ids"])==r.selected_ids and actual["writer_calls"]==1
    with pytest.raises(ValueError,match="stale"):
        execute_selected_current(core,journal,r,expected_sha256=r.sha256(),chosen=r.current_ids[0])


def test_main_no_preview_write_exact_same_windows():
    windows,scores=run(877,3)
    assert len(windows)==15 and all(w["exact_selection"] and w["actual"]["writer_calls"]==1 for w in windows)
