"""Actual controlled HKB current source ranking and raw coordinate controls."""
import json,time,statistics
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .benchmark_wisdm_phase_residual import ridge,LAMS
from .benchmark_wisdm_candidate_set import score
from .benchmark_contrastive_wisdm import select_mrr

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d,noise=.025);raw=b.dumps();nf=len(F);n=len(F)+len(C)
            for mode in ('raw_diagonal','cross_diagonal','cross_full'):
                t=time.perf_counter();a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode=mode,regs=(.001,.01,.1),maxiter=96)
                fit_ms=(time.perf_counter()-t)*1000;assert a.proof
                N=a.proof.normalization;xm,xs,ym,ys=map(np.asarray,N)
                X=(np.stack([(z[0]@_SIMPLEX).ravel()for z in p])-xm)/xs;Y=(np.stack([(z[1]@_SIMPLEX).ravel()for z in p])-ym)/ys
                g=np.array([i//4 for i in range(len(p))]);options=[]
                for lam in LAMS:
                    W,mx,my=ridge(X[:nf],Y[:nf],g[:nf],lam);bias=my-mx@W;fn=lambda a,b,W=W,bias=bias:score('raw',a@W+bias,b)
                    options.append((select_mrr(fn,X[nf:n],Y[nf:n],g[nf:n]),lam,fn))
                _,lam,affine=max(options,key=lambda z:(z[0],z[1]))
                hits={k:0 for k in ('current_contrastive','raw','affine')};ranks={k:[]for k in hits};calls=[];bytes_=[];ms=[]
                for i,q in enumerate(x):
                    j=i//4*4;targets=y[j:j+4];idx=i%4
                    t=time.perf_counter();z=rank_current_contrastive(b,proof=a.proof,query=q,candidates=targets);ms.append((time.perf_counter()-t)*1000);calls.append(z.source_calls);bytes_.append(z.source_bytes)
                    assert z.status=='numeric_ranking_only' and not z.identity_matches
                    dd=np.asarray([r.distance for r in z.rows])
                    # Oracle numerical control from the same authored fixture coordinates,
                    # not a measured alternative HKB requalification speed path.
                    distances=dict(current_contrastive=dd,raw=score('raw',X[n+i:n+i+1],Y[n+j:n+j+4])[0],affine=affine(X[n+i:n+i+1],Y[n+j:n+j+4])[0])
                    for k,v in distances.items():
                        rk=int(np.sum(v<=v[idx]));ranks[k].append(rk);hits[k]+=int(rk==1)
                assert b.dumps()==raw
                rows.append(dict(seed=seed,facets=d,mode=mode,held=len(x),top1=hits,mrr={k:float(np.mean(1./np.asarray(v)))for k,v in ranks.items()},
                    fit_reads=a.source_calls,fit_source_bytes=a.source_bytes,fit_ms=fit_ms,median_rank_ms=statistics.median(ms),rank_reads=sum(calls),rank_source_bytes=sum(bytes_),
                    selection_mrr=a.proof.selection_mrr,model_bytes=a.proof.model.model_bytes,normalization_bytes=8*sum(map(len,N)),affine_bytes=8*(X.shape[1]*Y.shape[1]+Y.shape[1]),affine_lambda=lam,
                    converged=a.proof.model.converged,steps=a.proof.model.steps))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
