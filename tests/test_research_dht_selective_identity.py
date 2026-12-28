from ziwago.research.dht_selective_identity import Policy,evaluate,fit

def view(target,top,scores):
    r=dict(target=target,top5=top,scores=scores)
    return {a:r for a in ("ca3_only","native_lsh","full_multimodal","exact_ca3_group_full")}

def test_repeated_views_count_as_single_risk_sample():
    o={(1,1,"base"):view(1,[2],[.8]),(1,1,"shift"):view(1,[2],[.8]),(1,2,"base"):view(None,[2],[.8])}
    r=evaluate(Policy("full",.3,.01),o)
    assert r["wrong"]==2 and r["bad_stored_samples"]==1 and r["bad_novel_samples"]==1

def test_fit_rejects_bad_calibration_without_using_holdout():
    o={(1,1,"base"):view(1,[1,2],[1.,.4]),(1,2,"base"):view(None,[2,1],[.6,.59])}
    (p,r),grid=fit(o);assert r["correct"]==1 and r["novel_false"]==0 and len(grid)==216
    assert p.select(view(None,[2,1],[1.,.4]))==2 # novel distribution shift can break policy
