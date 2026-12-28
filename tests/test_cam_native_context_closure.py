"""Exact bounded context-prefix DP, native ownership evidence tested in probe."""
import itertools,random,pytest
from ziwago.research.cam_native_context_closure import choose_closed_prefixes

def test_closure_prefers_score_with_required_prefix():
    paths=((0,1,2),(3,4),(5,))
    scores={0:.01,1:.02,2:.7,3:.1,4:.05,5:.08}
    selected,blocked,value=choose_closed_prefixes(paths,scores,set(range(6)),3)
    assert selected==(0,1,2) and blocked==() and value==.73
    selected,blocked,value=choose_closed_prefixes(paths,scores,{1,2,3,4,5},3)
    assert selected==(3,4,5) and blocked==(0,1,2) and value==pytest.approx(.23)

def test_brute_random_closure():
    rng=random.Random(277);paths=((0,1,2),(3,4),(5,))
    for _ in range(100):
        scores={i:rng.random() for p in paths for i in p}
        allowed={i for i in scores if rng.random()>.25}
        cost=rng.randint(1,6);got,blocked,score=choose_closed_prefixes(paths,scores,allowed,cost)
        best=0.
        for lens in itertools.product(*(range(len(p)+1) for p in paths)):
            ids={i for p,n in zip(paths,lens) for i in p[:n]}
            if ids<=allowed and len(ids)<=cost:best=max(best,sum(scores[i] for i in ids))
        assert score==pytest.approx(best) and set(got)<=allowed

def test_invalid_paths():
    with pytest.raises(ValueError):choose_closed_prefixes(((0,0),),{0:.2},{0},1)
    with pytest.raises(ValueError):choose_closed_prefixes(((0,),),{0:-.2},{0},1)
    with pytest.raises(ValueError):choose_closed_prefixes(((0,),),{1:.2},{0},1)
