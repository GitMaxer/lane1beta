from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,encode,decode
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_fpe_alignment import FPEAnchorPair
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive

def fixture(seed=27301,d=2,groups=11,m=4,overlap=False,noise=.025,held_shift=1.):
    rng=np.random.default_rng(seed);labels=LABELS[:d];train=tuple(f'a{g}:{i}'for g in range(groups-2)for i in range(m))
    heldx=tuple(f'xheld{g}:{i}'for g in range(2)for i in range(m));heldy=tuple(f'yheld{g}:{i}'for g in range(2)for i in range(m))
    left=(*train,*heldx);right=(*train,*heldy);ids=(*train,*heldx,*heldy,*(f'x:{n}'for n in left),*(f'y:{n}'for n in right))
    body=KnowledgeBody(f'contrastive-atlas-{seed}',ids,{'loc':('observer','object')});refs=[[],[]];points=[]
    for g in range(groups):
        for i in range(m):
            j=g*m+i;p=rng.dirichlet([.7,.7,.7],size=d)
            # Known induced nontrivial directed coordinate orientation.
            q=p[:,[1,2,0]];level=min(1.,noise*(held_shift if g>=groups-2 else 1.));q=(1-level)*q+level*rng.dirichlet([1,1,1],size=d);points.append((p,q))
            for k,(ctx,n,v)in enumerate((('x',left[j],p),('y',right[j],q))):
                for w in range(2):
                    gid=f'g{g}:w{w}'
                    if overlap and g==1 and k==0 and i==0 and w==0:gid='g0:w0'
                    body.write(witness(ctx,f'{ctx}:{n}',n,(v@_SIMPLEX).ravel(),gid,labels=labels,source=f'{ctx}:{n}:{w}'))
                pk=packet(ctx,f'{ctx}:{n}');f=body.read(pk);refs[k].append(FacetRequest(f.anchor,f.identity,pk))
    specs=tuple(RegionSpec(c,'scope',c,1,labels,tuple(r.packet for r in rr))for c,rr in zip(('x','y'),refs))
    pairs=tuple(FPEAnchorPair(x,y,i//m)for i,(x,y)in enumerate(zip(*refs))if i<len(train))
    cut=6*m;return body,specs,pairs[:cut],pairs[cut:],tuple(refs[0][len(train):]),tuple(refs[1][len(train):]),points

def test_actual_current_contrastive_ranking_cold_revision():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.001,.01,.1),maxiter=96)
    assert a.status=='candidate_orientation_only' and a.source_calls==72 and a.proof.model.model_bytes==160
    r=rank_current_contrastive(b,proof=a.proof,query=x[0],candidates=y[:4])
    assert r.status=='numeric_ranking_only' and len(r.rows)==4 and r.source_calls==77 and not r.identity_matches and not r.factual_match_verified and not r.execution_permitted
    assert rank_current_contrastive(KnowledgeBody.loads(raw),proof=a.proof,query=x[0],candidates=y[:4])==r and b.dumps()==raw
    assert rank_current_contrastive(b,proof=a.proof,query=x[0],candidates=y[:4],max_reads=76).source_calls==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert rank_current_contrastive(b,proof=a.proof,query=x[0],candidates=y[:4]).status=='stale_or_unqualified_model'

def test_group_dependence_wrong_role_support_and_same_query_mutation(monkeypatch):
    b,s,F,C,x,y,p=fixture(overlap=True)
    assert fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full').status=='dependent_declared_groups'
    b,s,F,C,x,y,p=fixture();a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,))
    with pytest.raises(ValueError):rank_current_contrastive(b,proof=a.proof,query=F[0].left,candidates=y[:4])
    with pytest.raises(ValueError):rank_current_contrastive(b,proof=a.proof,query=x[0],candidates=(F[0].right,*y[:3]))
    raw=b.dumps();original=KnowledgeBody.read
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    def changed(self,pk):
        if self is b and pk==y[-1].packet:self.write(encode(dict(obs,revision=1)),expected_prior=0)
        return original(self,pk)
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed during batch'):
        rank_current_contrastive(b,proof=a.proof,query=x[-1],candidates=y[-4:])
