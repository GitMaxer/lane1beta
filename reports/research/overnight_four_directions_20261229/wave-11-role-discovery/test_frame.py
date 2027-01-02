import copy
import pytest
from frame_guard import FrameGuard,words
from indexed import FrozenFrameIndex
from fixtures import training,cases
from ziwago.cortex.genesis_engine import EmergentOntologicalRoleDiscovery

def build(capacity=512):
    g=FrameGuard(capacity)
    for i,(_,p,r) in enumerate(training()):g.observe(str(i),p,r)
    return g

@pytest.mark.parametrize('name,kind,p,expected',cases())
def test_fixture(name,kind,p,expected):
    g=build();idx=FrozenFrameIndex(g);before=g.state()
    r=g.analyze(p)
    assert r['bindings']==expected
    assert idx.analyze(p)==r and idx.verify_on(g,p,r) and g.verify(p,r)
    assert before==g.state()
    if expected:
        raw=p.encode();a,b=r['span'];assert raw[a:b].decode()==next(iter(expected.values()))
        assert r['canonical'].encode()==raw[:a]+next(iter(expected)).encode()+raw[b:]

def test_stale_index_eviction_and_tamper():
    g=build();idx=FrozenFrameIndex(g);p=cases()[0][2]
    r=idx.analyze(p);assert idx.verify_on(g,p,r)
    bad=copy.deepcopy(r);bad['span'][0]+=1
    assert not idx.verify_on(g,p,bad) and not g.verify(p,bad)
    g.observe('extra','different thing','thing')
    assert not idx.verify_on(g,p,r)
    small=FrameGuard(2);small.observe('1','record mixing amber under pressure','amber')
    small.observe('2','monitor mixing cobalt under pressure','ready')
    i=FrozenFrameIndex(small);assert i.analyze(p)['bindings']=={'amber':'cobalt'}
    small.observe('3','separate observation','ready')
    assert not i.verify_on(small,p,i.analyze(p))
    assert not FrozenFrameIndex(small).analyze(p)['bindings']

def test_duplicate_rejected():
    g=FrameGuard();g.observe('same','p','r')
    with pytest.raises(ValueError):g.observe('same','other','r')

def test_same_prefix_native_hash_alias_and_context():
    import torch
    o=EmergentOntologicalRoleDiscovery(n_bins=2048)
    o.observe_sentence_stdp('contract targetone review');o.observe_sentence_stdp('contrast targettwo review')
    assert torch.equal(o.word_context_sdr['targetone'],o.word_context_sdr['targettwo'])
    by={}
    for d in (-2,-1,1,2):
        for i in range(2000):
            b=o._ctx_token_bits(f'item{i:05}',d);by.setdefault(b[0],set()).add(b)
    assert all(len(v)==1 for v in by.values())

def test_identical_structural_frame_not_semantic_proof():
    # A perfectly witnessed structural contrast can carry an unrelated predicate
    # value; this is a documented limit, NOT a correctness claim.
    g=FrameGuard()
    g.observe('a','record mixing amber under pressure','amber')
    g.observe('b','monitor mixing poison under pressure','ready')
    r=g.analyze('record mixing poison under pressure')
    assert r['bindings']=={'amber':'poison'}  # structural transfer alone unsafe.
