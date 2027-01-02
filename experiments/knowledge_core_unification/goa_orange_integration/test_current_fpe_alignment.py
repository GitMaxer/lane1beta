from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,encode,decode
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_phase_image import PhaseBasis
from .current_fpe_alignment import FPEAnchorPair,fit_current_fpe_alignment,project_current_fpe_alignment

def fixture(seed=26701,d=2,planes=8,bad=False):
    rng=np.random.default_rng(seed);names=tuple(f'a{i}'for i in range(15));ids=(*names,*(f'{ctx}:{n}'for ctx in ('x','y')for n in names))
    b=KnowledgeBody(f'fpe-alignment-{seed}',ids,{'loc':('observer','object')});refs=[[],[]];points=[]
    for i,n in enumerate(names):
        p=rng.dirichlet([1,1,1],size=d);points.append(p)
        for j,ctx in enumerate(('x','y')):
            q=p if not(bad and j==1 and 6<=i<9)else rng.dirichlet([1,1,1],size=d)
            point=q@_SIMPLEX
            for g in range(2):b.write(witness(ctx,f'{ctx}:{n}',n,point.ravel(),f'{ctx}:{n}:{g}',labels=LABELS[:d],source=f'{ctx}:{n}:{g}'))
            pk=packet(ctx,f'{ctx}:{n}');f=b.read(pk);refs[j].append(FacetRequest(f.anchor,f.identity,pk))
    specs=tuple(RegionSpec(ctx,'scope',ctx,1,LABELS[:d],tuple(r.packet for r in rr))for ctx,rr in zip(('x','y'),refs))
    pairs=tuple(FPEAnchorPair(x,y,i)for i,(x,y)in enumerate(zip(*refs)))
    A=rng.normal(size=(planes,d*2));perm=rng.permutation(planes);bias=rng.uniform(-.45,.45,planes)
    a=PhaseBasis(A,np.zeros(planes));bb=PhaseBasis(A[perm],bias)
    return b,specs,a,bb,pairs,points,tuple(perm)

def test_actual_current_alignment_projection_and_equal_source_revision():
    b,s,a,bb,p,points,perm=fixture();raw=b.dumps();ns=b._owner.namespace
    f=fit_current_fpe_alignment(b,namespace=ns,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8)
    assert f.status=='candidate_alignment' and f.source_calls==18 and f.proof.model.permutation==perm and f.proof.max_cal_error<1e-8
    x=project_current_fpe_alignment(b,proof=f.proof,request=p[9].left,depths=(6,6))
    truth=np.remainder(bb.matrix@(points[9]@_SIMPLEX).ravel()+bb.bias,1.)
    dist=np.abs(np.remainder(np.asarray(x.centers)-truth+.5,1.)-.5)
    assert x.status=='numeric_phase_candidate_only' and x.source_calls==19 and (dist<=np.asarray(x.radii)+1e-10).all() and not x.fractional_lift_qualified and not x.execution_permitted
    assert project_current_fpe_alignment(KnowledgeBody.loads(raw),proof=f.proof,request=p[9].left,depths=(6,6))==x and b.dumps()==raw
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='y:a0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert project_current_fpe_alignment(b,proof=f.proof,request=p[9].left,depths=(6,6)).status=='stale_or_unqualified_alignment'

def test_wrong_cal_and_group_controls_refuse():
    b,s,a,bb,p,points,perm=fixture(bad=True)
    r=fit_current_fpe_alignment(b,namespace=b._owner.namespace,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8)
    assert r.status=='independent_cal_refused'
    b,s,a,bb,p,points,perm=fixture()
    q=tuple(replace(x,group=0)for x in p[:9])
    r=fit_current_fpe_alignment(b,namespace=b._owner.namespace,specs=s,basis_a=a,basis_b=bb,fit=q[:6],cal=q[6:],permute=True)
    assert r.status=='independent_support_refused'

def test_read_budget_and_journal_epoch(monkeypatch):
    b,s,a,bb,p,points,perm=fixture();raw=b.dumps();ns=b._owner.namespace
    f=fit_current_fpe_alignment(b,namespace=ns,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8)
    denied=project_current_fpe_alignment(b,proof=f.proof,request=p[9].left,depths=(6,6),max_reads=18)
    assert denied.status=='insufficient_query_budget' and denied.source_calls==0
    original=KnowledgeBody.read
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='y:a0:0')
    def changed(self,pk):
        if self is b and pk==p[9].left.packet:
            self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    import pytest
    with pytest.raises(ValueError,match='current source changed during batch'):
        project_current_fpe_alignment(b,proof=f.proof,request=p[9].left,depths=(6,6))
