from tools.probes.deep_research_v_shd_multimodal_identity import unique_margin

def test_margin_abstains_exact_tie_and_close():
    assert unique_margin([],[]) is None
    assert unique_margin([1,2],[.7,.7]) is None
    assert unique_margin([1,2],[.7,.68]) is None
    assert unique_margin([1,2],[.7,.66])==1
    assert unique_margin([1],[.3])==1
