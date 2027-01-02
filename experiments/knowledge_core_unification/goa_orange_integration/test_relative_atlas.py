from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,extract
from ..goa_orange.test_cross_space import packet,witness
from .relative_atlas import align_relative_atlas,project_relative_current

def relative_world(seed=7307,translation=True):
    rng=np.random.default_rng(seed);nfit=8;ncal=4;nh=4;n=nfit+ncal+nh;per=4;nrows=n*per
    latent=rng.uniform(-.035,.035,(nrows,2));R=np.linalg.qr(rng.normal(size=(2,2)))[0];g=np.repeat(np.arange(n),per)
    x=latent.copy();y=latent@R
    if translation:x+=rng.uniform(-.10,.10,(n,2))[g];y+=rng.uniform(-.10,.10,(n,2))[g]
    ids=tuple(f'ent{i:03}'for i in range(nrows));body=KnowledgeBody(f'relative{seed}',(*ids,*(f'{k}:{i}'for k in ('a','b')for i in range(nrows))),{'loc':('observer','object')});spec=[]
    for ctx,v in (('a',x),('b',y)):
        ps=[]
        for i,k in enumerate(ids):
            left=f'{ctx}:{i}'
            for z in range(2):body.write(witness(ctx,left,k,v[i],f'{ctx}:actor{g[i]}:{z}',labels=(LABELS[0],),source=f'{ctx}:actor{g[i]}:{z}:{i}'))
            ps.append(packet(ctx,left))
        spec.append(RegionSpec(ctx,'scope',ctx,1,(LABELS[0],),tuple(ps)))
    ns=(nfit+ncal)*per;atlas=extract(body,(spec[0],replace(spec[1],packets=spec[1].packets[:ns])))
    a={p.identity:p.anchor for p in atlas.region('a').points};k=tuple(a[i]for i in ids)
    return body,tuple(spec),atlas,k[:nfit*per],k[nfit*per:ns],k[ns:],y[ns:]

def test_actual_relative_hkb_translation_nuisance_and_source_locality():
    b,s,a,f,c,h,y=relative_world();r=align_relative_atlas(a,'a','b',fit=f,cal=c,rank=2,tolerance=.01)
    assert r.candidate is not None
    pairs=tuple((h[i],h[i+1])for i in range(0,len(h),4))
    before=b.dumps();p=project_relative_current(b,a,r.candidate,pairs)
    assert p.status=='conditional_only'and b.dumps()==before
    for v,i in zip(p.pairs,range(0,len(h),4),strict=True):
        np.testing.assert_allclose(np.asarray(v.overlap)@np.asarray(v.basis),y[i+1]-y[i],atol=1e-10)
        assert not hasattr(v,'coordinate')and v.origin_groups and not v.execution_permitted
    cross=project_relative_current(b,a,r.candidate,((h[0],h[4]),))
    assert cross.pairs[0].status=='unqualified_common_origin'
    b.revoke(a.region('a').point(h[0]).pins[0]);after=project_relative_current(b,a,r.candidate,pairs)
    assert after.pairs[0].status=='unqualified_source_endpoint'and after.pairs[1:]==p.pairs[1:]
    b.revoke(a.region('b').point(f[0]).pins[0])
    assert project_relative_current(b,a,r.candidate,pairs).status=='stale_support_hkb'

def test_no_relative_gain_when_absolute_map_already_exact():
    b,s,a,f,c,h,y=relative_world(7319,False)
    r=align_relative_atlas(a,'a','b',fit=f,cal=c,rank=2,tolerance=.01)
    assert r.status=='no_relative_gain' and r.candidate is None
