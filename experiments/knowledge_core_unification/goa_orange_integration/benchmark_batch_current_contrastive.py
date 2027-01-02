"""One current model qualification across exact explicit ranking requests."""
import json,time,statistics
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive
def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d);a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.001,.01,.1),maxiter=96)
            for n in (2,4,8):
                requests=tuple(ContrastiveRankRequest(q,y[(i//4)*4:(i//4)*4+4])for i,q in enumerate(x[:n]));times={'serial':[],'batch':[]}
                for rep in range(3):
                    for mode in ('serial','batch')if rep%2==0 else('batch','serial'):
                        t=time.perf_counter()
                        if mode=='serial':r=tuple(rank_current_contrastive(b,proof=a.proof,query=q.query,candidates=q.candidates)for q in requests)
                        else:v=batch_rank_current_contrastive(b,proof=a.proof,requests=requests)
                        times[mode].append((time.perf_counter()-t)*1000)
                    assert r==v.rankings
                rows.append(dict(seed=seed,facets=d,requests=n,serial_calls=sum(a.source_calls for a in r),batch_calls=v.source_calls,serial_bytes=sum(a.source_bytes for a in r),batch_bytes=v.source_bytes,
                      serial_ms=statistics.median(times['serial']),batch_ms=statistics.median(times['batch']),exact_ranks=3*n))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
