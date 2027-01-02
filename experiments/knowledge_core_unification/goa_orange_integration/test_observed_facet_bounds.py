import numpy as np
import pytest
from dataclasses import replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,Query
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest,facet_bounds,rank_observed_facets

def test_exact_extrema_random_and_vertex_controls():
    rng=np.random.default_rng(21601)
    q=rng.dirichlet([1,1,1],size=8);x=rng.dirichlet([1,1,1],size=(96,8));w=rng.uniform(.1,2,8)
    qmask=rng.random(8)<.2;mask=rng.random((96,8))<.35
    qq=q.copy();xx=x.copy();qq[qmask]=np.nan;xx[mask]=np.nan
    l,h,n=facet_bounds(qq,xx,weights=w)
    true=((q-x)**2).sum(-1)@w
    assert (l<=true).all() and (h>=true).all()
    # Construct exact independent extremizers; shared unknown deltas can be zero.
    for j in range(len(x)):
        low=high=0.
        for k in range(len(q)):
            if not(qmask[k]or mask[j,k]):
                d=np.sum((q[k]-x[j,k])**2);low+=w[k]*d;high+=w[k]*d
            elif qmask[k]and mask[j,k]:high+=2*w[k]
            else:
                known=x[j,k]if qmask[k]else q[k]
                high+=w[k]*max(np.sum((known-v)**2)for v in np.eye(3))
        assert l[j]<=low<=l[j]+1e-6 and h[j]-1e-6<=high<=h[j]
        assert n[j]==np.sum(~(mask[j]|qmask))
    with pytest.raises(ValueError):facet_bounds(q,np.ones((1,8,3)))

def setup():
    labels=LABELS[:4];names=('q','near','far','partial','missing')
    b=KnowledgeBody('g49-facets',(*names,*(f'from:{n}'for n in names)),{'loc':('observer','object')});req=[];rows=[]
    # Stable vertex-near profiles make separation possible even with one missing facet.
    for i,n in enumerate(names):
        xy=np.zeros((4,2));xy[:,0]=.01 if n=='near'else -.35 if n in ('far','partial')else .35
        take=np.arange(4)if n!='partial'else np.array([0,1,2])
        for g in range(2):
            raw=witness('target',f'from:{n}',n,xy[take].ravel(),f'{n}:{g}',labels=tuple(labels[k]for k in take),source=f'{n}:{g}')
            if n!='missing':b.write(raw)
            rows.append(raw)
        p=packet('target',f'from:{n}');f=b.read(p)
        req.append(FacetRequest(f.anchor or 'missing-anchor',f.identity or 'missing-identity',p))
    s=RegionSpec('target','scope','target',1,labels,tuple(r.packet for r in req))
    return b,s,tuple(req),rows

def test_live_bound_refusal_revision_scope_and_batch():
    b,s,r,raw=setup();before=b.dumps()
    a=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=r[:1],candidates=r[1:4])
    assert a.hkb_calls==4 and a.results[0].separated==r[1].anchor and a.results[0].rows[0].shared_facets==4
    p=next(x for x in a.results[0].rows if x.anchor==r[3].anchor);assert p.shared_facets==3 and p.upper>p.lower
    assert b.dumps()==before and not a.execution_permitted
    x=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=r[:2],candidates=r[1:4])
    assert x.hkb_calls==4 and x.results[0]==a.results[0]
    z=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=r[:1],candidates=r[1:])
    assert z.results[0].status=='partial_scope' and z.results[0].separated is None
    b.revoke(next(pin for pin in p.pins if pin[0]=='partial:0'))
    y=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=r[:1],candidates=r[1:4])
    assert y.results[0].status=='partial_scope' and y.results[0].separated is None
    assert rank_observed_facets(b,namespace='wrong',spec=s,queries=r[:1],candidates=r[1:4]).hkb_calls==0
    with pytest.raises(ValueError):rank_observed_facets(b,namespace='g49-facets',spec=s,queries=r[:1],candidates=(replace(r[1],packet=r[0].packet),r[2]))

def test_partial_query_and_context_preflight():
    b,s,r,_=setup();a=rank_observed_facets(b,namespace='g49-facets',spec=s,queries=(r[3],),candidates=r[:3])
    assert all(x.shared_facets==3 for x in a.results[0].rows)
    wrong=replace(Query.parse(r[0].packet),time=2).wire()
    with pytest.raises(ValueError):rank_observed_facets(b,namespace='g49-facets',spec=replace(s,packets=s.packets+(wrong,)),queries=(replace(r[0],packet=wrong),),candidates=r[1:4])
