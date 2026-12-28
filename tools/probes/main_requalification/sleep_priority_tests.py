import torch
from tools.probes.deep_research.sleep_priority_v32 import run

def test_main_actual_preview_and_one_current_write_matched():
    torch.set_num_threads(1)
    windows,scores=run(853,3)
    assert len(windows)==15
    for w in windows:
        assert w["preview_rollback"]
        assert w["actual"]["writer_calls"]==1
        assert w["actual"]["selected_ids"]==w["preview"]["selected_ids"]
        assert w["chosen"] in w["eligible"]
        assert not any(r["writer_called"] and not r["current"] for r in w["actual"]["rows"])
    assert all(r["native_old_support"] and r["native_current_support"] for r in scores if not r["contested"])
