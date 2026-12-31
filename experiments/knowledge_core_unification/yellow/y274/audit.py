"""Independent native-frame, equal-Gram, spectral objective and SVD readout audit."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode

def verify(d):
    assert d['assets']=={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    r=d['result'];assert r['seed'] in (21811,21813,21817) and r['rollback_exact'] and r['no_native_training']
    W=decode(r['encoder']);F=np.array(r['cue_basis']);C=np.array(r['complement']);X=np.array(r['cues']);Z=np.array(r['codes']);rows=r['rows']
    assert W.shape==(128,256) and X.shape==Z.shape==(48,64)
    T=np.c_[F,C];np.testing.assert_allclose(T.T@T,np.eye(64),atol=1e-10)
    np.testing.assert_allclose(X@C,0,atol=1e-8)
    parts=np.array([v['split'] for v in rows]);fit=parts==0;cal=parts==1;held=parts==2;Y=np.array([v['target'] for v in rows])
    assert [int(fit.sum()),int(cal.sum()),int(held.sum())]==[24,12,12] and len(rows)==48
    for key in ('source','cue','witnesses'):
        groups=[]
        for i in range(3):
            groups.append({z for v in rows if v['split']==i for z in ([json.dumps(p,sort_keys=True) for p in v[key]] if key=='witnesses' else [v[key]])})
        assert not any(groups[i]&groups[j] for i in range(3) for j in range(i))
    ticks=0;worst=0.
    def frame(v):
        nonlocal ticks,worst
        p=decode(v['raw']);q=decode(v['vectors']);w=np.array(v['winners'])
        assert p.shape==(4,128) and q.shape==(4,256) and w.shape==(4,)
        assert np.all((w>=0)&(w<=128))
        pred=(p*(w>0)[:,None])@W;worst=max(worst,float(np.max(abs(pred-q))))
        np.testing.assert_allclose(pred,q,atol=2e-6,rtol=1e-6);assert np.all(q[w==0]==0);ticks+=4
        i=next((i for i,n in enumerate(w) if n),None);assert v['first']==i
        return i,None if i is None else q[i].astype(float)
    def stim(x,z,g):
        u=x/np.linalg.norm(x);v=z-(z@u)*u;v/=np.linalg.norm(v)
        return np.stack([(np.sqrt(1-g*g)*u-g*v)*np.linalg.norm(x),(np.sqrt(1-g*g)*u+g*v)*np.linalg.norm(x)])
    def pair(p,x,z,g):
        u=decode(p['inputs']);np.testing.assert_allclose(u,stim(x,z,g),atol=3e-6,rtol=1e-6)
        a,v=frame(p['minus']);b,w=frame(p['plus'])
        return u,None if a is None or b is None or a!=b else (w-v)/2
    J=[];nref=0;recs=r['calibration'];dim=C.shape[1];assert len(recs)==4*dim
    for n,(ci,g) in enumerate(((0,.15),(0,.35),(1,.15),(1,.35))):
        vals=[]
        for j,p in enumerate(recs[n*dim:(n+1)*dim]):
            assert p['cue_index']==ci and p['gain']==g and p['direction']==j
            _,z=pair(p,X[ci],C[:,j],g)
            if z is None:nref+=1;vals.append(np.zeros(256))
            else:vals.append(z/g)
        J.append(vals)
    assert ticks==r['calibration_ticks']==32*dim and nref==r['calibration_refused']
    if nref:
        assert r['status']=='calibration_refused' and r['physical_ticks']==ticks
        return dict(seed=r['seed'],status=r['status'],ticks=ticks,projection_max_error=worst)
    J=np.array(J);z=Z[fit]@C;z-=z.mean(0);S=z.T@z/len(z)
    A=np.mean(J@J.transpose(0,2,1),axis=0)/256;mean=J.mean(0);B=mean@mean.T/256;H=2*B-A
    ce=np.linalg.eigvalsh(S)[::-1];ev=np.linalg.eigvalsh(H)[::-1];ae=np.linalg.eigvalsh(A)[::-1]
    result=r['objectives'];np.testing.assert_allclose(result['code_eigenvalues'],ce,atol=1e-12);np.testing.assert_allclose(result['stable_eigenvalues'],ev,atol=1e-12);np.testing.assert_allclose(result['amplitude_eigenvalues'],ae,atol=1e-12)
    maps={k:np.array(v) for k,v in r['maps'].items()};assert set(maps)=={'fixed','amplitude','stable','reverse','sham'}
    gram=[]
    for mode,R in maps.items():
        np.testing.assert_allclose(R.T@R,np.eye(64),atol=1e-9);np.testing.assert_allclose(R@F,F,atol=1e-9)
        U=C.T@R@C;cov=U@S@U.T
        if mode!='sham':
            for k,M in (('amplitude',A),('coherent',B),('variation',A-B),('stable',H)):
                np.testing.assert_allclose(result['objectives'][mode][k],np.trace(M@cov),atol=1e-12,rtol=1e-9)
        gram.append(np.concatenate([stim(x,R@z,.35) for x,z in zip(X,Z)]))
    np.testing.assert_allclose(result['objectives']['stable']['stable'],ce@ev,atol=1e-12)
    np.testing.assert_allclose(result['objectives']['reverse']['stable'],ce@ev[::-1],atol=1e-12)
    np.testing.assert_allclose(result['objectives']['amplitude']['amplitude'],ce@ae,atol=1e-12)
    for u in gram:np.testing.assert_allclose(u@u.T,gram[0]@gram[0].T,atol=1e-8,rtol=1e-9)
    comparisons=0;maxdelta=0.
    def score(data,s):
        nonlocal comparisons,maxdelta
        a=np.array(data);mu=a[fit].mean(0);Q=a[fit]-mu;scale=max(np.sqrt(np.mean(np.sum(Q*Q,axis=1))),1e-12);Q=Q/scale
        U,sv,V=np.linalg.svd(Q,full_matrices=False);ym=Y[fit].mean(0);res=Y[fit]-ym
        def pred(l,mask):
            W0=(V.T*(sv/(sv*sv+l)))@(U.T@res)
            return ((a[mask]-mu)/scale)@W0+ym
        grid=(.001,.01,.1,1.,10.)
        ce=[np.mean((pred(l,cal)-Y[cal])**2) for l in grid];l=s['lambda_chosen'];assert l in grid
        np.testing.assert_allclose(ce[grid.index(l)],s['cal_mse'],atol=1e-10);assert ce[grid.index(l)]<=min(ce)+1e-10
        p=pred(l,held);maxdelta=max(maxdelta,float(np.max(abs(p-np.array(s['held_predictions'])))))
        np.testing.assert_allclose(p,s['held_predictions'],atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(np.mean((p-Y[held])**2),s['held']['mse'],atol=1e-10);comparisons+=p.size
    stock=[]
    for v in r['stock']:
        _,q=frame(v);stock.append(q)
    if all(v is not None for v in stock):score(stock,r['stock_score'])
    else:assert r['stock_score'] is None
    for mode,a in r['arms'].items():
        R=maps[mode];outs=[];ins=[]
        for p,x,z in zip(a['records'],X,Z,strict=True):
            u,v=pair(p,x,R@z,.35);outs.append(v);ins.append((u[1].astype(float)-u[0].astype(float))/2)
        assert a['refused']==sum(v is None for v in outs);score(ins,a['input'])
        if all(v is not None for v in outs):score(outs,a['mesh'])
        else:assert a['mesh'] is None
    # Native producer also executed one revocation bypass; exact record equality asserted there.
    assert r['revoked_exact_stock'] and r['physical_ticks']==ticks+4
    arms=r['arms'];qualified=bool(r['stock_score'] is not None and all(a['mesh'] is not None for a in arms.values()) and all(arms['stable']['mesh']['held']['mse']<v for v in [r['stock_score']['held']['mse']]+[a['mesh']['held']['mse'] for k,a in arms.items() if k!='stable']+[a['input']['held']['mse'] for a in arms.values()]))
    assert qualified==r['qualified']
    return dict(seed=r['seed'],status=r['status'],ticks=r['physical_ticks'],projection_max_error=worst,held_coordinate_comparisons=comparisons,max_prediction_delta=maxdelta,qualified=qualified)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[verify(json.loads(v.read_text())) for v in a.paths];print(res)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
