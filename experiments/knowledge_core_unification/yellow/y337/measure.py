"""Dense SVD, guarded QR dense, coordinate memory parity and strong dense-read comparison."""
import argparse,json,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y332.geometry import feature,old_span
from ..y334.secant import step
from ..y335.span import Span
from .memory import Memory
def observed(doc):
    c=doc['capture'];m=c['manifest'];truth={s:np.asarray(m['truth'][s]['target']) for s in m['subjects']}
    def x(r):
        if r['first'] is None:return None
        z=r['rows'][r['first']];assert z['current_events']>0;return feature(unpack(z['lanes']['basal']),'centered')
    out={}
    for arm,ac in c['arms'].items():
        rows=[];M=np.zeros((256,len(next(iter(truth.values())))));N=M.copy();mem=Memory(*M.shape);span=Span(256);max_M=max_QR=max_read=max_drift=max_mse=0.;nupdate=0;decisions=0;read_examples=[]
        for part in ('old','new'):
            ph=ac['phases'][part]
            for r in ph['training']:
                a=x(r)
                if a is None:continue
                t=truth[r['source']];Q=old_span(rows,256);R=span.basis;assert Q.shape==R.shape
                old=mem.dense.copy();oldc=mem.C.copy();M,b=step(M,a,t,Q,2);N,d=step(N,a,t,R,2);applied=mem.add(a,t);span.add(a);assert b['applied']==d['applied']==applied;decisions+=1
                if rows:max_drift=max(max_drift,float(np.max(abs(np.asarray(rows)@(mem.dense-old)))))
                if mem._dense is None:np.testing.assert_array_equal(oldc,mem.C[:len(oldc)])
                max_M=max(max_M,float(np.max(abs(M-mem.dense))));max_QR=max(max_QR,float(np.max(abs(N-mem.dense))));nupdate+=int(applied);rows.append(a)
            for r in ph['read']:
                a=x(r)
                if a is None:continue
                t=truth[r['source']];p=a@M;q=mem.predict(a);max_read=max(max_read,float(np.max(abs(p-q))));max_mse=max(max_mse,abs(float(np.mean((p-t)**2)-np.mean((q-t)**2))))
                if part=='new':read_examples.append(a)
        for r in ac['swap']:
            a=x(r)
            if a is None:continue
            t=truth[r['address_source']];p=a@M;q=mem.predict(a);max_read=max(max_read,float(np.max(abs(p-q))));max_mse=max(max_mse,abs(float(np.mean((p-t)**2)-np.mean((q-t)**2))))
        assert max(max_M,max_QR,max_read,max_drift)<=1e-9 and max_mse<=1e-10
        X=np.asarray(read_examples);dense=mem.dense;times={}
        for name,f in (('dense',lambda:X@dense),('factor_kernel',lambda:(X@mem.span.basis)@mem.C if mem._dense is None else X@dense),('factor_validated',lambda:mem.predict(X))):
            start=time.perf_counter()
            for _ in range(500):r=f()
            times[name]=(time.perf_counter()-start)/500
            np.testing.assert_allclose(r,X@dense,atol=1e-9,rtol=0.)
        out[arm]=dict(decisions=decisions,updates=nupdate,rank=mem.span.basis.shape[1],fallback=mem._dense is not None,max_operator=max_M,max_vs_qr=max_QR,max_read=max_read,max_mse=max_mse,max_old_drift=max_drift,bytes=mem.bytes(),dense_bytes=M.nbytes,dense_with_same_geometry=M.nbytes+mem.bytes()['basis']+mem.bytes()['rinv']+mem.bytes()['source_rows'],read_seconds=times)
    return dict(seed=m['seed'],arms=out,new_physical_ticks=0)
def scale(w,d,r,seed):
    rng=np.random.default_rng(seed);a=rng.normal(size=(r,w));a/=np.linalg.norm(a,axis=1)[:,None];y=rng.normal(size=(r,d));mem=Memory(w,d);M=np.zeros((w,d));span=Span(w)
    for x,t in zip(a,y):
        M,_=step(M,x,t,span.basis,2);span.add(x);mem.add(x,t)
    err=float(np.max(abs(M-mem.dense)));assert err<1e-9
    X=rng.normal(size=(32,w));X/=np.linalg.norm(X,axis=1)[:,None];dense=mem.dense;times={}
    for name,f in (('dense',lambda:X@dense),('factor_kernel',lambda:(X@mem.span.basis)@mem.C if mem._dense is None else X@dense),('factor_validated',lambda:mem.predict(X))):
        tt=[]
        for _ in range(3):
            start=time.perf_counter()
            for _ in range(250):q=f()
            tt.append((time.perf_counter()-start)/250)
        times[name]=float(np.median(tt));np.testing.assert_allclose(q,X@dense,atol=1e-9,rtol=0.)
    return dict(width=w,fields=d,rank=r,bytes=mem.bytes(),dense_bytes=M.nbytes,dense_with_same_geometry=M.nbytes+mem.bytes()['basis']+mem.bytes()['rinv']+mem.bytes()['source_rows'],read_seconds=times,max_operator=err)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--scale',action='store_true');a=p.parse_args()
    res=dict(actual=[observed(json.loads(f.read_text())) for f in a.paths],scale=[scale(w,d,r,33700+i) for i,(w,d,r) in enumerate(((256,32,8),(256,32,16),(256,32,32),(256,32,64),(512,128,32),(512,128,128)))] if a.scale else [])
    print([(r['seed'],[(k,v['rank'],v['max_operator'],v['bytes']['coefficients'],v['dense_bytes'],v['read_seconds']) for k,v in r['arms'].items()]) for r in res['actual']],res['scale']);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
