"""Actual and generated batched contextual read arithmetic parity."""
import argparse,json,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y340.relation import centered,transform
from ..y332.geometry import old_span
from ..y343.normalize import normalize
from ..y344.project import project
from .batch import read
def scalar(X,D,M,Q,T):
    out=[];valid=[];rho=[]
    for x in X:
        y=x+D;n=float(np.linalg.norm(y))
        if n<=1e-12:out.append(np.zeros(32));valid.append(False);rho.append(0.);continue
        z,r=normalize(y/n,M,Q);rho.append(r);valid.append(z is not None);out.append(np.zeros(32) if z is None else project(transform(z,T)))
    return np.asarray(out),np.asarray(valid),np.asarray(rho)
def compare(X,D,M,Q,T,repeats):
    scalar_out=scalar(X,D,M,Q,T);batch_out=read(X,D,M,Q,T)
    np.testing.assert_array_equal(scalar_out[1],batch_out[1]);np.testing.assert_allclose(scalar_out[0],batch_out[0],atol=1e-10,rtol=0.);np.testing.assert_allclose(scalar_out[2],batch_out[2],atol=1e-12,rtol=0.)
    times={}
    for name,f in (('scalar',scalar),('batch',read)):
        tt=[]
        for _ in range(3):
            start=time.perf_counter()
            for _ in range(repeats):f(X,D,M,Q,T)
            tt.append((time.perf_counter()-start)/repeats)
        times[name]=float(np.median(tt))
    return dict(rows=len(X),valid=int(batch_out[1].sum()),max_output=float(np.max(abs(scalar_out[0]-batch_out[0]))),max_rho=float(np.max(abs(scalar_out[2]-batch_out[2]))),seconds=times,speed=times['scalar']/times['batch']),batch_out
def observed(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];out={}
    for arm,ac in c['arms'].items():
        if ac['chart'] is None or ac['transform'] is None:continue
        M=unpack(ac['operator']);D=unpack(ac['chart']);T=ac['transform'];features=[];X=[];pred=[]
        def feat(r):
            if r['first'] is None:return None
            return centered(unpack(r['rows'][r['first']]['lanes']['basal']),seed,arm,r['context'])
        for r in ac['trainA']:
            v=feat(r)
            if v is not None:features.append(v)
        Q=old_span(features,256)
        for r in ac['read']:
            if r['context']!='B':continue
            u=feat(r)
            if u is not None:X.append(u);pred.append(r['predictions']['native'])
        v,b=compare(np.asarray(X),D,M,Q,T,100)
        for i,p in enumerate(pred):
            if p is None:assert not b[1][i]
            else:assert b[1][i];np.testing.assert_allclose(b[0][i],p,atol=1e-10,rtol=0.)
        out[arm]=v
    return dict(seed=seed,new_physical_ticks=0,arms=out)
def scale(n,seed):
    rng=np.random.default_rng(seed);Q=np.linalg.qr(rng.normal(size=(256,32)))[0];M=Q@rng.normal(size=(32,32));X=rng.normal(size=(n,32))@Q.T+.05*rng.normal(size=(n,256));X/=np.linalg.norm(X,axis=1)[:,None];D=.01*rng.normal(size=256);T=dict(dest=rng.permutation(8).tolist(),triangle=[rng.permutation(3).tolist() for _ in range(8)])
    v,_=compare(X,D,M,Q,T,max(3,256//n));return v
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--scale',action='store_true');a=p.parse_args()
    res=dict(actual=[observed(json.loads(f.read_text())) for f in a.paths],scale=[scale(n,35200+n) for n in (16,128,1024)] if a.scale else [])
    print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
