from .ordered_native_role_readback import may_advance
def test_queue_advances_only_after_actual_nonempty_local_eos():
    base=dict(native_surface_verified=True,learned_eos=True,empty=False,eventless_decisions=0)
    assert may_advance(base,2)
    assert not may_advance(base,0)
    assert not may_advance(base,True)
    for k,v in [('native_surface_verified',False),('learned_eos',False),('empty',True),('eventless_decisions',1)]:
        assert not may_advance(dict(base,**{k:v}),2)
