from ziwago.research.cam_version_batch import _BATCH,deferred_digest_if_batch

def test_closed_guard_only_own_exact_scope():
    s={};other={};b=dict(scope=s,mode="deferred",gate_calls=0,deferred=0,checked=0)
    assert not deferred_digest_if_batch(s)
    t=_BATCH.set(b)
    try:
        assert not deferred_digest_if_batch(other)
        assert deferred_digest_if_batch(s)
        assert b["deferred"]==1 and b["gate_calls"]==1
        b["mode"]="per_query"
        assert not deferred_digest_if_batch(s)
        assert b["checked"]==1 and b["gate_calls"]==2
    finally:_BATCH.reset(t)
