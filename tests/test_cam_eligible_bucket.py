from ziwago.research.cam_eligible_bucket import expanded_buckets_if_scoped

def test_outside_explicit_scope_native_exact():
    a={1,2,3};assert expanded_buckets_if_scoped(object(),0,a,None) is a
