import math,pytest
from conditional import history_key,kbytes,rank,chemistry_weight
from collections import Counter

def row(tick,text,verified=True):return dict(tick=tick,text=text,verified=verified,input_sha='producer')
def test_order_not_set():
    a,b=row(10,'A'),row(11,'B')
    assert history_key([a,b],12)==('A','B')
    assert history_key([row(10,'B'),row(11,'A')],12)==('B','A')
    assert kbytes('x',('A','B'))!=kbytes('x',('B','A'))
def test_gap_and_missing_and_future():
    a,b=row(10,'A'),row(11,'B')
    assert history_key([a],12) is None
    assert history_key([a,b],11) is None
    assert history_key([a,b],13) is None
    assert history_key([a,row(12,'B')],13) is None
    assert history_key([a,row(11,'B',False)],12) is None
def test_leading_context_not_last_two():
    a,b=row(10,'A'),row(11,'B')
    assert history_key([row(9,'junk'),a,b],12)==('A','B')
def test_exact_utf8_delimiters():
    assert kbytes('café',('a','b'))!=kbytes('cafe\u0301',('a','b'))
    assert kbytes('a|b',('c','d'))!=kbytes('a',('b|c','d'))
def test_fixed_and_chemical_source_factor():
    bits=(1<<128)-1
    owners={1:dict(source_code=bits,history_codes=[0,bits]),2:dict(source_code=bits,history_codes=[bits,0])}
    assert rank(owners,bits,[bits,0],.6)[0][1]==2
    assert rank(owners,bits,[bits,0],chemistry_weight(.875))[0][1]==2
    assert rank(owners,bits,[bits,0],0)[0][1]==1
    assert rank(owners,bits,[bits,0],.6)[0][2]==rank(owners,bits,[bits,0],chemistry_weight(.125))[0][2]==1
def test_late_cutoff_cannot_recover_owner():
    m={i:dict(source_code=5,history_codes=[i,i]) for i in range(12)}
    early=rank(m,5,[11,11],.6);source=rank(m,5,[11,11],0)
    late=rank(m,5,[11,11],.6,candidates=[x[1] for x in source])
    assert early[0][1]==11 and all(x[1]!=11 for x in late)
def test_rank_ignores_response_and_exact_strings():
    m={4:dict(source_code=2,history_codes=[1,2],response='answer',source='x'),9:dict(source_code=2,history_codes=[2,1],response='other',source='xx')}
    a=rank(m,2,[2,1],.6)
    for x in m.values():x.update(response='different',source='nonsense')
    assert rank(m,2,[2,1],.6)==a
def test_weight_bounds():
    assert chemistry_weight(0)>chemistry_weight(1)>0
    for v in [-1,1.1,float('nan'),float('inf')]:
        with pytest.raises(ValueError):chemistry_weight(v)
    with pytest.raises(ValueError):rank({},1,None,-.2)
def test_missing_history_no_score():
    m={i:dict(source_code=2,history_codes=[i,i]) for i in range(5)}
    a=rank(m,2,None,.6);assert all(x[3]==0 for x in a)
