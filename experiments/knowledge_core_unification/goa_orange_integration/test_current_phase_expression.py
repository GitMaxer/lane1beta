from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_observed_ball_atlas import setup
from .current_phase_image import PhaseBasis
from .current_phase_expression import PhaseSourceAtom,issue_current_phase_expression,verify_current_phase_expression

def fixture():
    b,z,r=setup();ns=b._owner.namespace;A=np.random.default_rng(25901).normal(size=(32,4))
    basis=PhaseBasis(A,np.zeros(32))
    ctx=PhaseSourceAtom('context',r[3],(3,3));alias=PhaseSourceAtom('ctx_alias',replace(r[3],packet=b' '+r[3].packet+b' '),(3,3))
    atoms=(PhaseSourceAtom('q',r[0],(3,3)),PhaseSourceAtom('c',r[1],(3,3)),ctx,alias)
    kw=dict(namespace=ns,spec=z,basis=basis,atoms=atoms,query_terms=(('q',1),('context',1)),candidate_terms=(('c',1),('ctx_alias',1)))
    return b,kw,r

def test_actual_alias_shared_context_source_and_cold_revision():
    b,kw,r=fixture();raw=b.dumps()
    a=issue_current_phase_expression(b,**kw)
    assert a.status=='current_explicit_expression' and a.source_calls==3 and len(a.atoms)==3
    assert a.atoms[-1].names==('context','ctx_alias')and not a.execution_permitted
    assert a.shared_score[1]-a.shared_score[0]<a.independent_score[1]-a.independent_score[0]
    assert verify_current_phase_expression(KnowledgeBody.loads(raw),receipt=a,**kw)==a and b.dumps()==raw
    assert verify_current_phase_expression(b,receipt=replace(a,shared_score=(0.,1.)),**kw)is None
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=issue_current_phase_expression(b,**kw)
    assert fresh.shared_score==a.shared_score and fresh.model_sha!=a.model_sha and fresh.binding_sha!=a.binding_sha
    assert verify_current_phase_expression(b,receipt=a,**kw)is None

def test_preflight_caps_and_missing_and_conflicting_alias():
    b,kw,r=fixture()
    assert issue_current_phase_expression(b,**kw,max_reads=2).source_calls==0
    a=kw['atoms']
    with pytest.raises(ValueError):issue_current_phase_expression(b,**dict(kw,atoms=(*a[:-1],replace(a[-1],depths=(4,4)))))
    with pytest.raises(ValueError):issue_current_phase_expression(b,**dict(kw,query_terms=(('unknown',1),)))
    missing=(*a[:1],replace(a[1],request=r[4]),*a[2:])
    assert issue_current_phase_expression(b,**dict(kw,atoms=missing),missing='refuse').status=='missing_requested_facet'
    free=issue_current_phase_expression(b,**dict(kw,atoms=missing))
    assert free.status=='current_explicit_expression' and free.atoms[1].actual_depths==(0,3)

def test_canonical_multiplicity_cap_before_any_source_read(monkeypatch):
    b,kw,r=fixture();stock=KnowledgeBody.read;reads=[]
    def count(owner,p,*a,**k):reads.append(p);return stock(owner,p,*a,**k)
    monkeypatch.setattr(KnowledgeBody,'read',count)
    atom=kw['atoms'][0]
    with pytest.raises(ValueError):issue_current_phase_expression(b,**dict(kw,atoms=(atom,),query_terms=(('q',16),),candidate_terms=(('q',-16),)))
    assert not reads
