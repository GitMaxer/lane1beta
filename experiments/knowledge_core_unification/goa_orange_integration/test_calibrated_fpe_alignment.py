from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,encode,decode
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_phase_image import PhaseBasis
from .current_fpe_alignment import FPEAnchorPair,fit_current_fpe_alignment
from .calibrated_fpe_alignment import calibrate_fpe_residual,project_calibrated_fpe

def fixture(seed=26801,d=2,planes=8,n=34,noise=.06,held_shift=1.,overlap=False):
    rng=np.random.default_rng(seed);names=tuple(f'a{i}'for i in range(n));ids=(*names,*(f'{ctx}:{x}'for ctx in ('x','y')for x in names))
    b=KnowledgeBody(f'fpe-residual-{seed}',ids,{'loc':('observer','object')});refs=[[],[]];points=[]
    for i,name in enumerate(names):
        p=rng.dirichlet([1,1,1],size=d)
        level=0 if i<9 else min(1.,noise*rng.uniform(0.,2.)*(held_shift if i>=28 else 1.))
        y=(1-level)*p+level*rng.dirichlet([1,1,1],size=d)
        points.append((p,y))
        for j,(ctx,v) in enumerate(zip(('x','y'),(p,y))):
            for g in range(2):
                gid=f'{ctx}:{name}:{g}'
                if overlap and i==9 and j==0 and g==0:gid='x:a0:0'
                b.write(witness(ctx,f'{ctx}:{name}',name,(v@_SIMPLEX).ravel(),gid,labels=LABELS[:d],source=f'{ctx}:{name}:{g}'))
            pk=packet(ctx,f'{ctx}:{name}');f=b.read(pk);refs[j].append(FacetRequest(f.anchor,f.identity,pk))
    specs=tuple(RegionSpec(ctx,'scope',ctx,1,LABELS[:d],tuple(r.packet for r in rr))for ctx,rr in zip(('x','y'),refs))
    pairs=tuple(FPEAnchorPair(x,y,i)for i,(x,y)in enumerate(zip(*refs)))
    A=rng.normal(size=(planes,d*2));perm=rng.permutation(planes);bias=rng.uniform(-.45,.45,planes)
    a=PhaseBasis(A,np.zeros(planes));bb=PhaseBasis(A[perm],bias)
    return b,specs,a,bb,pairs,points

def _model(b,s,a,bb,p):
    return fit_current_fpe_alignment(b,namespace=b._owner.namespace,specs=s,basis_a=a,basis_b=bb,fit=p[:6],cal=p[6:9],permute=True,tolerance=1e-8).proof

def test_independent_third_split_risk_rank_cold_revision():
    b,s,a,bb,p,points=fixture();f=_model(b,s,a,bb,p);raw=b.dumps()
    c=calibrate_fpe_residual(b,alignment=f,residual_pairs=p[9:28],alpha=(1,10))
    assert c.status=='candidate_residual_envelope' and c.proof.order_rank==18 and len(c.proof.group_scores)==19
    assert c.source_calls==56 and 0<c.proof.radius<.5
    x=project_calibrated_fpe(b,proof=c.proof,request=p[28].left,query_group=28,depths=(12,12))
    assert x.status=='candidate_target_envelope' and x.source_calls==57 and x.informative_planes==8 and not x.exchangeability_verified and not x.target_authority and not x.execution_permitted
    assert x==project_calibrated_fpe(KnowledgeBody.loads(raw),proof=c.proof,request=p[28].left,query_group=28,depths=(12,12))
    assert b.dumps()==raw
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='y:a12:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert project_calibrated_fpe(b,proof=c.proof,request=p[28].left,query_group=28,depths=(12,12)).status=='stale_or_unqualified_residual'

def test_small_group_full_circle_and_disjoint_controls():
    b,s,a,bb,p,_=fixture();f=_model(b,s,a,bb,p)
    c=calibrate_fpe_residual(b,alignment=f,residual_pairs=p[9:13])
    assert c.status=='insufficient_calibration_groups' and c.proof.radius==.5 and c.proof.order_rank==5
    x=project_calibrated_fpe(b,proof=c.proof,request=p[28].left,query_group=28,depths=(12,12))
    assert x.status=='full_circle_abstention' and x.target_candidate_radii==(.5,)*8
    assert project_calibrated_fpe(b,proof=c.proof,request=p[28].left,query_group=28,depths=(12,12),max_reads=26).source_calls==0
    with pytest.raises(ValueError):project_calibrated_fpe(b,proof=c.proof,request=p[28].left,query_group=1,depths=(12,12))
    with pytest.raises(ValueError):calibrate_fpe_residual(b,alignment=f,residual_pairs=p[6:10])
    o=(replace(p[9],group=0),*p[10:13])
    assert calibrate_fpe_residual(b,alignment=f,residual_pairs=o).status=='residual_group_overlap'
    b,s,a,bb,p,_=fixture(overlap=True);f=_model(b,s,a,bb,p)
    assert calibrate_fpe_residual(b,alignment=f,residual_pairs=p[9:13]).status=='residual_group_overlap'
