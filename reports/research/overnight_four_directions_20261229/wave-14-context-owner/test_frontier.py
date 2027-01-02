import random,pytest
from conditional import rank
from frontier import FactorFrontier
def test_equality_bound_stable_tie():
    m={4:dict(source_code=0,history_codes=[0,0]),1:dict(source_code=1,history_codes=[0,0])}
    assert FactorFrontier(m).search(0,[0,0],.6,1)['ranked']==rank(m,0,[0,0],.6,1)
    # Equal-code groups can't lose even lower-ID owner; insertion order irrelevant.
    m={i:dict(source_code=5,history_codes=[0,0]) for i in reversed(range(12))}
    f=FactorFrontier(m);r=f.search(5,[0,0],.6,5)
    assert r['ranked']==rank(m,5,[0,0],.6,5) and r['owners_visited']==12
def test_random_exactness():
    g=random.Random(44);m={i:dict(source_code=g.getrandbits(128),history_codes=[g.getrandbits(128),g.getrandbits(128)]) for i in range(500)}
    for i in range(200):m[i]['source_code']=m[499]['source_code']
    f=FactorFrontier(m)
    for _ in range(50):
        q=g.choice(list(m.values()));src=q['source_code'];ctx=q['history_codes']
        for w in (0.,.15,.6,1.05):
            for k in (1,5,20):
                assert f.search(src,ctx,w,k)['ranked']==rank(m,src,ctx,w,k)
def test_missing_context():
    m={i:dict(source_code=i,history_codes=[i,i]) for i in range(12)}
    assert FactorFrontier(m).search(1,None,.6)['ranked']==rank(m,1,None,.6)
def test_no_owner_loss_in_group():
    m={i:dict(source_code=0,history_codes=[i,i]) for i in range(24)}
    f=FactorFrontier(m)
    assert f.search(0,[23,23],.6)['ranked'][0][1]==23
def test_no_data():
    assert FactorFrontier({}).search(1,[1,1],.6)['ranked']==[]
