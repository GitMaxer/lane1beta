"""N31 independent shared missing-variable variance and ball certificate checks."""
from types import SimpleNamespace
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_integration import partial_ball_geometry as b

V=np.eye(3)


def violations(c,r,p,w):return np.array([sum(float(np.dot(x-y,x-y))*ww for x,y,ww in zip(p,center,w,strict=True))-rad for center,rad in zip(c,r,strict=True)])


def independent(c,r,p,w,tolerance=1e-10):
    lo=[];hi=[]
    for center,rad in zip(c,r,strict=True):
        a=-rad;h=-rad
        for x,y,ww in zip(p,center,w,strict=True):
            if np.isfinite(x).all():v=float(np.dot(x-y,x-y))*ww;a+=v;h+=v
            else:h+=max(float(np.dot(v-y,v-y))*ww for v in V)
        lo.append(a);hi.append(h)
    pad=(tolerance+1024*np.finfo(float).eps)*np.maximum(1.,np.abs(r)+2*sum(w))
    return np.array(lo),np.array(hi),pad


def barycenter_value(c,r,p,w,lam):
    # Independent direct squared-distance evaluation, not pairwise D form.
    q=np.array(p,copy=True);missing=np.isnan(q).all(-1)
    q[missing]=np.sum(c[:,missing,:]*lam[:,None,None],axis=0)
    return float(np.sum(lam*violations(c,r,q,w)))


def verify(c,r,p,w,d):
    if d.state==-1:
        lam=np.asarray(d.certificate_weights);assert lam.shape==(len(c),)and np.isfinite(lam).all()and(lam>=0).all()and abs(lam.sum()-1)<1e-12
        direct=barycenter_value(c,r,p,w,lam)
        assert d.certified_lower>0 and direct>=d.certified_lower-1e-13*max(1.,sum(w),max(r)) and direct>0
    elif d.state==1:
        _,upper,pad=independent(c,np.asarray(r),np.asarray(p),w)
        assert (upper<0).all() and not d.certificate_weights
    else:assert not d.certificate_weights
    assert not d.execution_permitted and d.pair_checks<=120 and d.dual_calls<=1


def test_exact_variance_barycenter_pair_matrix_and_extrema_random():
    rng=np.random.default_rng(23261);checks=0
    for D in (1,3,9,24,64):
        for k in range(24):
            n=2+k%7;c=rng.dirichlet([.25,.7,1.3],size=(n,D));full=rng.dirichlet([.6,.8,1.],size=D);p=full.copy();p[rng.random(D)<.5]=np.nan
            if k%4==0:p[:]=np.nan
            if k%5==0:c[1]=c[0]
            w=10**rng.uniform(-12,6,D);r=rng.uniform(0,2*sum(w),n)
            L,U,M,pad,pk=b._problem(c,r,p,w,1e-10);lo,hi,pad0=independent(c,r,p,w)
            tol=2e-13*max(1.,sum(w),max(r))
            np.testing.assert_allclose(L,lo,rtol=0,atol=tol);np.testing.assert_allclose(U,hi,rtol=0,atol=tol);np.testing.assert_allclose(pad,pad0,rtol=0,atol=tol)
            assert np.array_equal(M,M.T)and np.all(np.diag(M)==0)and (M>=0).all()
            for i,j in ((0,1),(n-1,0)):
                direct=sum(float(np.dot(x-y,x-y))*ww for x,y,ww in zip(c[i,~pk],c[j,~pk],w[~pk],strict=True))
                assert abs(M[i,j]-direct)<=tol
            for lam in (rng.dirichlet(np.ones(n)),np.full(n,1./n),np.eye(n)[0]):
                formula=float(np.sum(lam*L)+.5*np.sum((lam[:,None]*lam[None,:])*M));direct=barycenter_value(c,r,p,w,lam)
                assert abs(formula-direct)<=tol
                # The candidate completion is the SAME point for all centers.
                assert float(np.sum(lam*violations(c,r,full,w)))>=formula-tol
                checks+=1
    assert checks==360
    # Accepted near-simplex tolerance: unconstrained barycenter may not be
    # exact simplex. Variance remains lower, not authenticated exact minimum.
    c=np.array([[[.5,.5,5e-11]],[[.1,.2,.7]]]);p=np.full((1,3),np.nan);r=np.array([0.,0.]);w=np.ones(1);lam=np.array([.5,.5]);L,U,M,pad,_=b._problem(c,r,p,w,0.)
    mu=(lam[:,None,None]*c).sum(0);assert mu.sum()!=1.
    lower=float(lam@L+.5*np.sum((lam[:,None]*lam[None,:])*M));q=mu/mu.sum()
    assert float(lam@violations(c,r,q,w))>=lower-1e-14


def test_pair_analytic_optimum_multiball_contradiction_and_boundary():
    c=V[:,None,:];p=np.full((1,3),np.nan);w=np.ones(1)
    for radius in (.4,.5-1e-8,.5-1e-12,.5,.5+1e-12,.5+1e-8,.6):
        r=np.array([radius]*2);d=b.partial_ball_membership(c[:2],r,p,mode='pair');verify(c[:2],r,p,w,d)
        assert d.state==(-1 if radius<=.5-1e-8 else 0)
        if d.state==-1:np.testing.assert_array_equal(d.certificate_weights,[.5,.5])
    r=np.array([.6]*3)
    assert b.partial_ball_membership(c,r,p,mode='pair').state==0
    d=b.partial_ball_membership(c,r,p,mode='dual');assert d.state==-1 and d.certified_lower>.0666;verify(c,r,p,w,d)
    for radius in (2/3-1e-12,2/3,2/3+1e-12,2/3+1e-8):assert b.partial_ball_membership(c,[radius]*3,p,mode='dual').state==0
    # Asymmetric two-ball optimum independently maximize via direct dense
    # evaluation and exact derivative at arbitrary center separations.
    rng=np.random.default_rng(23267)
    for _ in range(32):
        c=rng.dirichlet([.7,.4,.9],size=2);c=c[:,None,:];r=rng.uniform(0,.15,2);L,U,D,pad,_=b._problem(c,r,p,w,1e-10)
        t=float(np.clip((L[0]-L[1]+D[0,1])/(2*D[0,1]),0.,1.))if D[0,1]>0 else float(L[0]>=L[1]);exact=barycenter_value(c,r,p,w,np.array([t,1-t]))
        sampled=max(barycenter_value(c,r,p,w,np.array([u,1-u]))for u in np.linspace(0,1,501))
        assert exact>=sampled-1e-13
        d=b.partial_ball_membership(c,r,p,mode='pair');verify(c,r,p,w,d)
        if exact>max(pad):assert d.state==-1 and abs(d.certificate_weights[0]-t)<1e-12
        if D[0,1]==0:assert d.state==0
    identical=np.repeat(V[:1,None,:],2,axis=0)
    assert b.partial_ball_membership(identical,[.01,.02],p,mode='pair').state==0


def test_random_complete_standalone_oracle_and_partial_no_false_strict():
    rng=np.random.default_rng(23269);decisions=0
    for D in(1,3,9,24,64):
        for k in range(24):
            n=6;c=rng.dirichlet([.3,.6,1.1],size=(n,D));full=rng.dirichlet([.5,.9,1.],size=D);w=10**rng.uniform(-12,6,D);p=full.copy();p[rng.random(D)<.45]=np.nan
            dist=violations(c,np.zeros(n),full,w)
            if k%3==0:r=dist+max(1.,sum(w))*1e-3
            elif k%3==1:r=np.maximum(0,dist-max(1.,sum(w))*1e-3)
            else:r=np.maximum(0,dist+rng.uniform(-1e-11,1e-11,n)*max(1.,sum(w)))
            for tol in (0.,1e-10):
                pad=(tol+1024*np.finfo(float).eps)*np.maximum(1.,np.abs(r)+2*sum(w));g=violations(c,r,full,w)
                true=-1 if (g>pad).any()else 1 if(g<-pad).all()else 0
                complete=b.partial_ball_membership(c,r,full,weights=w,tolerance=tol)
                assert complete.state==true and complete.pair_checks==complete.dual_calls==0
                for mode in ('independent','pair','dual'):
                    out=b.partial_ball_membership(c,r,p,weights=w,mode=mode,tolerance=tol);verify(c,r,p,w,out)
                    assert out.state==0 or out.state==true;decisions+=1
    assert decisions==720
    # Tiny positive weights and near-identical centers cannot yield a fake
    # positive lower under outward arithmetic margin.
    c=np.array([[[1.,0.,0.]],[[np.nextafter(1.,0.),1-np.nextafter(1.,0.),0.]]]);p=[[np.nan]*3]
    for w in ([1e-300],[1e-12],[1e6]):
        for mode in ('pair','dual'):assert b.partial_ball_membership(c,[0.,0.],p,weights=w,mode=mode,tolerance=0.).state==0


def test_untrusted_multi_ball_proposal_and_aggregate_shape_caps(monkeypatch):
    from scipy import optimize
    c=V[:,None,:];p=[[np.nan]*3]
    # Feasible centroid at radius 2/3+epsilon. Proposals cannot assert out.
    for lam in (None,np.ones(1),np.array([np.nan]*3),np.array([np.inf]*3),np.array([-1.,2.,0.]),np.zeros(3),np.array([1e308]*3),np.ones(3),np.array([1.,0.,0.])):
        monkeypatch.setattr(optimize,'minimize',lambda *a,lam=lam,**kw:SimpleNamespace(success=True,x=lam))
        x=b.partial_ball_membership(c,[.68]*3,p,mode='dual')
        assert x.state==0 and not x.certificate_weights and x.dual_calls==1
    seen=[]
    def fail(*a,**kw):seen.append(kw);return SimpleNamespace(success=False,x=np.ones(3)/3)
    monkeypatch.setattr(optimize,'minimize',fail)
    x=b.partial_ball_membership(c,[.6]*3,p,mode='dual');assert x.state==0 and len(seen)==1 and seen[0]['options']['maxiter']==128
    for C,r,q,w in ((np.empty((0,1,3)),[],p,None),(np.repeat(c[:1],17,axis=0),[1.]*17,p,None), (np.full((1,65,3),1/3),[1.],np.full((65,3),np.nan),None),
                    (c,[-1.,1.,1.],p,None),(c,[1e9+1,1.,1.],p,None),(c,[np.nan,1.,1.],p,None),(c,[1.],p,None),
                    (np.full((3,1,3),np.nan),[1.]*3,p,None),(c,[1.]*3,[[.5,np.nan,.5]],None),(c,[1.]*3,[[.2,.2,.2]],None),(c,[1.]*3,p,[-1.]),(c,[1.]*3,p,[1e6+1]),(c,[1.]*3,p,[np.inf])):
        with pytest.raises(ValueError):b.partial_ball_membership(C,r,q,weights=w)
    for kw in (dict(mode='other'),dict(max_pairs=True),dict(max_pairs=121),dict(tolerance=-1e-8),dict(tolerance=float('nan')),dict(tolerance=.1)):
        with pytest.raises(ValueError):b.partial_ball_membership(c,[1.]*3,p,**kw)
    def forbidden(*args,**kw):raise AssertionError('invalid whole-query group invoked solver')
    monkeypatch.setattr(optimize,'minimize',forbidden)
    with pytest.raises(ValueError):b.partial_ball_query((c,[.6]*3),((c,[1.]*3),)*9,p,mode='dual')
    C=np.repeat(c[:1],16,axis=0);valid=(C,[3.]*16)
    with pytest.raises(ValueError):b.partial_ball_query((c,[.6]*3),(valid,valid),p,mode='dual')
    with pytest.raises(ValueError):b.partial_ball_query((c,[.6]*3),((c,[np.nan]*3),),p,mode='dual')
    state,ds=b.partial_ball_query(valid,(valid,),p,mode='dual');assert state==-1 and len(ds)==2
    with pytest.raises(ValueError):b.partial_ball_query(valid,(valid,(c[:1],[3.])),p,mode='dual')


def test_exclusion_three_valued_geometry_and_work_caps():
    c=V[:,None,:];p=[[np.nan]*3];broad=(c[:1],[3.]);bad=(c[:2],[.4,.4]);ambig=(c[:1],[.2]);all_inside=(c[:2],[3.,3.])
    for pos,exc,mode,state in ((broad,(bad,),'independent',0),(broad,(bad,),'pair',1),(broad,(ambig,),'dual',0),(broad,(all_inside,),'dual',-1),(bad,(),'pair',-1)):
        actual,ds=b.partial_ball_query(pos,exc,p,mode=mode);assert actual==state and all(not x.execution_permitted for x in ds)
    for cap in (0,1,2,3,120):
        out=b.partial_ball_membership(c,[.6]*3,p,mode='pair',max_pairs=cap)
        assert out.state==0 and out.pair_checks<=min(cap,3)
