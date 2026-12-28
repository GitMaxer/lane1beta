from ziwago.research.recovery_rollout_receipt import _recovery_receipt
def test_recovery_receipt_exact_extra_physical_frames():
    receipts=[dict(tick_before=4,tick_after=7),dict(tick_before=7,tick_after=13)]
    dwell=[dict(recovery_extra_windows_used=0,recovery_windows=[{"actual_ticks":3}]),dict(recovery_extra_windows_used=1,recovery_windows=[{"actual_ticks":3},{"actual_ticks":3}])]
    result=dict(mesh_recovery=dict(enabled=True,executed=True,extra_windows_per_silent_token_cap=1,extra_windows_used=1,extra_ticks_used=3))
    assert _recovery_receipt(result,1,dwell,receipts)
    wrong=dict(mesh_recovery={**result["mesh_recovery"],"extra_ticks_used":2})
    assert not _recovery_receipt(wrong,1,dwell,receipts)
    assert not _recovery_receipt(result,0,dwell,receipts)
