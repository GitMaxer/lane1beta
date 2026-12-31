"""Fixed full-SVD vs guarded chronological span, on actual receipts and generated scale."""
import argparse,json,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y332.geometry import feature,old_span
from ..y334.secant import step
from .span import Span

def observed(doc):
    c=doc['capture'];m=c['manifest'];groups=m['groups'];truth={s:np.asarray(m['truth'][s]['target']) for s in m['subjects']}
    def x(r):
        if r['first'] is None:return None
        z=r['rows'][r['first']];assert z['current_events']>0;return feature(unpack(z['lanes']['basal']),'centered')
    out={}
    for arm,ac in c['arms'].items():
        rows=[];M=np.zeros((256,len(next(iter(truth.values())))));N=M.copy();span=Span(256);max_proj=max_M=max_read=max_drift=max_mse=0.;nupdate=0;svd_s=qr_s=0.;decisions=0
        for part in ('old','new'):
            ph=ac['phases'][part]
            for r in ph['training']:
                a=x(r)
                if a is None:continue
                t=truth[r['source']]
                t0=time.perf_counter();Q=old_span(rows,256);svd_s+=time.perf_counter()-t0
                R=span.basis;assert Q.shape==R.shape
                max_proj=max(max_proj,float(np.max(abs(Q@Q.T-R@R.T))))
                M1,b=step(M,a,t,Q,2);N1,d=step(N,a,t,R,2);assert b['applied']==d['applied'];decisions+=1
                if rows:
                    drift=float(np.max(abs(np.asarray(rows)@(N1-N))));max_drift=max(max_drift,drift)
                M,N=M1,N1;nupdate+=int(b['applied']);max_M=max(max_M,float(np.max(abs(M-N))))
                rows.append(a);t0=time.perf_counter();span.add(a);qr_s+=time.perf_counter()-t0
                assert len(rows)==len(span.rows)
            for r in ph['read']:
                a=x(r)
                if a is None:continue
                t=truth[r['source']];p=a@M;q=a@N
                max_read=max(max_read,float(np.max(abs(p-q))));max_mse=max(max_mse,abs(float(np.mean((p-t)**2)-np.mean((q-t)**2))))
        for r in ac['swap']:
            a=x(r)
            if a is None:continue
            t=truth[r['address_source']];p=a@M;q=a@N;max_read=max(max_read,float(np.max(abs(p-q))));max_mse=max(max_mse,abs(float(np.mean((p-t)**2)-np.mean((q-t)**2))))
        assert max(max_proj,max_M,max_read,max_drift)<=1e-9 and max_mse<=1e-10
        out[arm]=dict(decisions=decisions,updates=nupdate,rank=span.basis.shape[1],appends=span.appends,duplicates=span.duplicates,svd_fallback=span.fallback,rebuilds=span.rebuilds,max_projector=max_proj,max_operator=max_M,max_read=max_read,max_mse=max_mse,max_old_drift=max_drift,svd_seconds=svd_s,incremental_seconds=qr_s)
    return dict(seed=m['seed'],arms=out,new_physical_ticks=0)
def scale(w,n,seed):
    rng=np.random.default_rng(seed);a=rng.normal(size=(n,w));a/=np.linalg.norm(a,axis=1)[:,None]
    times={};basis={}
    for mode in ('svd','qr','incremental'):
        tt=[]
        for _ in range(3):
            start=time.perf_counter()
            if mode=='incremental':
                s=Span(w)
                for x in a:s.add(x)
                Q=s.basis;assert not s.fallback
            else:
                for i in range(1,len(a)+1):
                    Q=old_span(a[:i],w) if mode=='svd' else np.linalg.qr(a[:i].T,mode='reduced')[0]
            tt.append(time.perf_counter()-start)
        times[mode]=float(np.median(tt));basis[mode]=Q
    residual=float(np.max(abs(basis['svd']@basis['svd'].T-basis['incremental']@basis['incremental'].T)));assert residual<1e-9
    return dict(width=w,rows=n,median_seconds=times,speed_svd=times['svd']/times['incremental'],speed_qr=times['qr']/times['incremental'],max_projector=residual)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--scale',action='store_true');a=p.parse_args()
    res=dict(actual=[observed(json.loads(f.read_text())) for f in a.paths],scale=[scale(w,n,33500+w) for w,n in ((256,128),(512,256),(1024,256))] if a.scale else [])
    print([(r['seed'],[(k,v['rank'],v['svd_fallback'],v['max_operator'],v['svd_seconds']/v['incremental_seconds']) for k,v in r['arms'].items()]) for r in res['actual']],res['scale']);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
