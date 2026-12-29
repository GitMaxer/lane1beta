import random,json
from pathlib import Path
import pytest,torch
from packed import *
HERE=Path(__file__).parent
@pytest.mark.parametrize('seed',[1,2,3])
def test_exact_radius_pigeonhole(seed):
    rng=random.Random(seed);q=rng.getrandbits(128);codes={i:rng.getrandbits(128) for i in range(120)}
    # Correlated codes at fixed radii, including boundary values.
    for i,r in enumerate((0,1,7,8,15,16,22,23,24,31),120):
        mask=sum(1<<j for j in rng.sample(range(128),r));codes[i]=q^mask
    idx=MIH(codes)
    for r in (0,7,8,15,16,22,23,24,31):
        actual=idx.radius(q,r,200)['ranked'];expected=sorted((int(x^q).bit_count(),eid) for eid,x in codes.items() if int(x^q).bit_count()<=r)
        assert actual==expected
def test_tie_order_and_empty_ball():
    codes={7:1,2:2,9:1<<50}
    assert flat_knn(codes,0)==[(1,2),(1,7),(1,9)]
    assert MIH(codes).radius(0,0)['ranked']==[]
    assert MIH(codes).radius(0,1)['ranked']==[(1,2),(1,7),(1,9)]
def test_pack_roundtrip_popcount():
    x=torch.zeros(128);x[[0,5,127]]=1;y=torch.zeros(128);y[[0,6,127]]=1
    assert (pack(x)^pack(y)).bit_count()==2
    with pytest.raises(ValueError):pack(torch.zeros(64))
def test_actual_packed_receipts_exact_radius():
    d=json.loads((HERE/'packed_metrics.json').read_text())
    for r in d['runs']:
        for q in r['rows']:
            assert q['radius']['ranked']==[x for x in q['flat'] if x[0]<=r['radius']]
            if q['owner'] is None:assert q['receipt'] is None
