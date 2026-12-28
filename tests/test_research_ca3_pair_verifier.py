from tools.probes.deep_research_v_ca3_pair_verifier import fit,evaluate
def test_novel_upper_and_calibration_fail_closed():
    r=dict(arm="a",seed=1,regime="x",key_id=1,noise_bits=0,correct_score=.9,hard_negative_score=.4,old_score=.5,catalogue_unique_target=True)
    n=dict(arm="a",distinct=True,max_score=.6)
    (t,m,x),_=fit([r],[n],"a")
    assert x["positive_accepted"]==1 and x["novel_false_upper"]==0
    assert evaluate([r],[dict(n,max_score=.99)],"a",t,m)["novel_false_upper"]==1
