import math
import pytest
import torch
from tools.probes.nightlab_round13_sequence_teacher import compile_paths,score_lattice,study

VOCAB=[8,2,31,5]
EOS=31
PATHS=[((8,),2),((8,2),1),((5,2),1)]

def receipts(paths=PATHS,values=None):
    r,_=compile_paths(paths,VOCAB,EOS)
    return {p:dict(tokens=VOCAB,prefix=p,eventful=True,
             logits=torch.tensor([.1,.2,.3,.4],dtype=torch.float64) if values is None else values.clone())
            for p in r}

def test_shared_prefix_masses_and_hazard_decomposition():
    r,w=compile_paths(PATHS,VOCAB,EOS)
    assert r[()]=={8:3,5:1} and r[(8,)]=={31:2,2:1}
    d=score_lattice(PATHS,VOCAB,EOS,receipts())
    assert d['complete'] and d['weighted_coverage']==1
    assert math.isclose(d['expected_sequence_nll'],d['expected_hazard_nll']+d['expected_weighted_content_nll'])
    assert d['any_acceptable_nll']<min(r['native_nll'] for r in d['sequences'])
    assert math.isclose(next(r['teacher_eos'] for r in d['prefixes'] if r['prefix']==[8]),2/3)

@pytest.mark.parametrize('bad',[[((),1)],[((8,31),1)],[((True,),1)],[((8,),0)],[((8,),True)],[((8,),1),((8,),2)],[((7,),1)]])
def test_bad_path_admission(bad):
    with pytest.raises(ValueError):compile_paths(bad,VOCAB,EOS)

def test_silence_never_uniform_or_complete():
    r=receipts();r[(8,)]['eventful']=False
    d=score_lattice(PATHS,VOCAB,EOS,r)
    assert not d['complete'] and d['expected_sequence_nll'] is None and d['any_acceptable_nll'] is None
    assert 0<d['weighted_coverage']<1 and d['partial_scored_mass_nll']>0
    assert next(x for x in d['prefixes'] if x['prefix']==[8])['native_eos'] is None

def test_missing_prefix_and_mismatched_vocab():
    r=receipts();r.pop((8,2))
    with pytest.raises(ValueError,match='prefix'):score_lattice(PATHS,VOCAB,EOS,r)
    r=receipts();r[()]['tokens']=VOCAB[::-1]
    with pytest.raises(ValueError,match='vocabulary'):score_lattice(PATHS,VOCAB,EOS,r)

def test_high_eos_logit_preserves_continuation_loss():
    d=score_lattice(PATHS,VOCAB,EOS,receipts(values=torch.tensor([-1000.,-998.,1000.,-997.],dtype=torch.float64)))
    assert math.isfinite(d['expected_sequence_nll'])
    root=next(r for r in d['prefixes'] if not r['prefix'])
    assert root['native_eos']==1.0 and root['hazard_ce']>1900
    assert root['factorization_error']<1e-9

@pytest.mark.parametrize('silent',[False,True])
def test_actual_native_shared_prefix_exact_and_no_silent_fabrication(silent):
    d=study(19,silent)
    assert d['anchor_sha']==d['restored_sha']
    assert d['repeat_prefix_receipts']==3
    assert d['shared_prefix']['all_receipts_exact']
    assert d['shared_prefix']['physical_ticks_sum']==17
    assert d['shared_prefix']['independent_teacher_physical_ticks']==30
    assert len(d['shared_prefix']['branch_restores'])==1
    assert len(d['score']['prefixes'])==5
    if silent:
        assert not d["score"]["complete"] and d["score"]["weighted_coverage"]==0
        assert d["score"]["partial_scored_mass_nll"] is None
    else:
        assert d['score']['complete'] and d['score']['weighted_coverage']==1
