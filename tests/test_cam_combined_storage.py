"""Combined actual native frame, history carrier, and reference-delta storage."""
from tools.probes.cam_native_phase60 import run
def test_actual_combined_native_storage():
    r=run(359,8)
    assert r["reconstructed_archive_exact"] and r["load"]==8
    for m in r["arms"]:
        assert all(r["arms"][m][k]==r["arms"]["dense"][k] for k in ("native","replay","normalized_after"))
