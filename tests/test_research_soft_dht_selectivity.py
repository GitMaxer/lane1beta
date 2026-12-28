from tools.probes.deep_research_v_soft_dht_selectivity import Policy,evaluate,fit

def view(target,ids,scores):
    r=dict(target=target,noise=.1,top5=ids,scores=scores)
    return {a:r for a in ("native_lsh","exact","soft2","soft4")}

def test_calibration_selects_correct_coverage_with_novel_refusal():
    obs=[((1,1),view(1,[1,2],[.95,.4])),((1,"novel:2"),view(None,[2,1],[.6,.59]))]
    (p,r),grid=fit(obs)
    assert r["correct"]==1 and r["novel_false"]==0 and len(grid)==324
    assert evaluate(p,[((2,"novel:3"),view(None,[1,2],[.95,.4]))])["novel_false"]==1
