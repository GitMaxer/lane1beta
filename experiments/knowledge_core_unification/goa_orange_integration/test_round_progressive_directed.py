import struct
import numpy as np
import pytest
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_directed_score_bounds import model
from .directed_score_bounds import PreparedDirectedScore
from .progressive_directed_cells import progressive_directed_read
from .round_progressive_directed import round_progressive_read,replay_rounds

def test_round_one_exact_step_parity_and_multi_round_replay():
    rng=np.random.default_rng(27511);d=4;m=model('cross_full',2*d,rng);mean=rng.normal(size=2*d);scale=np.exp(rng.uniform(-1,1,d*2));x=rng.normal(size=2*d)
    p=rng.dirichlet([.25,.25,.25],size=(6,d));prepared=PreparedDirectedScore(m,x,mean,scale)
    score=m.score(x[None],((p@_SIMPLEX).reshape(len(p),2*d)-mean)/scale,source_view='a',target_view='b')[0]
    for policy in ('adaptive','fixed_uniform','fixed_query'):
        a=progressive_directed_read(prepared,p,budget_bits=6*d*2*8,policy=policy,max_depth=12)
        b=round_progressive_read(prepared,p,budget_bits=6*d*2*8,policy=policy,round_width=1,max_depth=12)
        assert (a.winner,a.possible,a.depths,a.codes,a.lower,a.upper,a.logical_bits)==(b.winner,b.possible,b.depths,b.codes,b.lower,b.upper,b.logical_bits)
        for width in (4,8,16):
            c=round_progressive_read(prepared,p,budget_bits=6*d*2*8,policy=policy,round_width=width,max_depth=12)
            assert all(l<=v<=h for l,v,h in zip(c.lower,score,c.upper))and(c.winner is None or c.winner==int(np.argmin(score)))
            dd,cc,rr=replay_rounds(c.round_wire,len(p),d,max_depth=12)
            assert np.array_equal(dd,c.depths)and np.array_equal(cc,c.codes)and rr==c.rounds
            assert len(c.round_wire)==2*c.rounds+c.logical_bits

def test_round_requests_do_not_depend_on_new_children_and_malformed_wire():
    rng=np.random.default_rng(27513);d=2;m=model('cross_diagonal',2*d,rng);p=rng.dirichlet([1,1,1],size=(4,d));q=p.copy();q[3,1]=rng.dirichlet([1,1,1])
    prepared=PreparedDirectedScore(m,np.ones(2*d),np.zeros(2*d),np.ones(2*d))
    a=round_progressive_read(prepared,p,budget_bits=8,round_width=4,policy='adaptive',stop_when_certified=False)
    b=round_progressive_read(prepared,q,budget_bits=8,round_width=4,policy='adaptive',stop_when_certified=False)
    assert a.rounds==b.rounds==1
    wa=struct.unpack('!5H',a.round_wire);wb=struct.unpack('!5H',b.round_wire)
    assert wa[0]==wb[0]==4 and tuple(z>>2 for z in wa[1:])==tuple(z>>2 for z in wb[1:])
    for malformed in (b'\x00',struct.pack('!3H',2,0,1),struct.pack('!2H',1,255<<8)):
        with pytest.raises(ValueError):replay_rounds(malformed,4,d)
