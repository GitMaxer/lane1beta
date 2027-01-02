import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,extract,align
from ..goa_orange.test_cross_space import packet,witness
from .context_product_atlas import ProductFactor,rank_context_product

def product_world(seed=5261,nh=12):
    rng=np.random.default_rng(seed);nfit=12;ncal=6;n=nfit+ncal+nh;entities=tuple(f'ent{i:03}'for i in range(n));ctx=('a','b','c','d')
    body=KnowledgeBody(f'product{seed}',(*entities,*(f'{k}:{i}'for k in ctx for i in range(n))),{'loc':('observer','object')});factors=[];anchors=None
    for j,(source,target,d)in enumerate((('a','b',2),('c','d',4))):
        x=rng.uniform(-.1,.1,(n,d));rot=np.linalg.qr(rng.normal(size=(d,d)))[0];y=x@rot+rng.uniform(-.02,.02,d);spec=[]
        labels=tuple(LABELS[:d//2])
        for key,z in ((source,x),(target,y)):
            ps=[]
            for i,k in enumerate(entities):
                left=f'{key}:{i}'
                for g in range(2):body.write(witness(key,left,k,z[i],f'{key}:{i}:{g}',labels=labels))
                ps.append(packet(key,left))
            spec.append(RegionSpec(key,'scope',key,1,labels,tuple(ps)))
        a=extract(body,tuple(spec));ids={v.identity:v.anchor for v in a.region(source).points};kk=tuple(ids[k]for k in entities)
        if anchors is None:anchors=kk
        else:assert anchors==kk
        m=align(a,source,target,fit_anchors=kk[:nfit],validation_anchors=kk[nfit:nfit+ncal],tolerance=.01).candidate
        assert m
        # FIT-only scale, never use held target to estimate scale.
        diff=y[:nfit,None,:]-y[None,:nfit,:];scale=float(np.sqrt(np.mean(np.sum(diff**2,axis=-1))))
        factors.append(ProductFactor(f'factor{j}',a,m,scale))
    return body,tuple(factors),anchors[nfit+ncal:],anchors[nfit:nfit+ncal]

def test_product_equivalent_to_explicit_scaled_concat_and_context_source_locality():
    b,f,h,q=product_world();before=b.dumps();shares=np.array([[1.,0.],[0.,1.],[.3,.7]])
    r=rank_context_product(b,f,h,q[:3],shares)
    assert all(v.status=='candidate_only'for v in r.results)
    for j,row in enumerate(r.results):
        for v in row.candidates:
            x=[];y=[]
            for contribution in v.factors:
                i=int(contribution.name[-1]);scale=np.sqrt(shares[j,i])/f[i].scale
                x.extend(np.asarray(contribution.coordinate)*scale)
                y.extend(np.asarray(f[i].atlas.region(f[i].transform.target).point(q[j]).coordinate)*scale)
            np.testing.assert_allclose(v.squared_distance,np.sum((np.asarray(x)-np.asarray(y))**2),rtol=1e-14)
            assert not v.execution_permitted
    assert b.dumps()==before
    one=rank_context_product(b,f,h,q[:1],shares[:1]);assert one.factor_calls[1][1]==0
    b.revoke(f[0].atlas.region(f[0].transform.target).point(f[0].transform.fit_anchors[0]).pins[0])
    after=rank_context_product(b,f,h,q[:3],shares)
    assert not after.results[0].candidates and not after.results[2].candidates and after.results[1]==r.results[1]
    assert rank_context_product(b,f,h,q[1:2],shares[1:2]).factor_calls[0][1]==0

def test_scoped_product_never_widens_explicit_candidate_inventory():
    import pytest
    b,f,h,q=product_world(nh=18);s=np.array([[1.,0.],[0.,1.],[.3,.7]])
    sets=(h[:8],h[5:13],h[10:]);union=tuple(dict.fromkeys(k for p in sets for k in p))
    r=rank_context_product(b,f,union,q[:3],s,candidate_sets=sets)
    for i,local in enumerate(sets):
        ref=rank_context_product(b,f,local,q[i:i+1],s[i:i+1])
        assert r.results[i]==ref.results[0] and {x.anchor for x in r.results[i].candidates}==set(local)
    with pytest.raises(ValueError):rank_context_product(b,f,h,q[:3],s,candidate_sets=(h[:2],h[2:4],h[4:6]))
