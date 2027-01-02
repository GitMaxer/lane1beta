"""Isolated process RSS high-water mark, same HKB fixture/output inventory."""
import argparse,json,resource,time
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .current_progressive_interval_set import progressive_current_interval_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set

def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=(27301,27303,27307),required=True);a.add_argument('--arm',choices=('separate','batch'),required=True);q=a.parse_args()
    d={27301:2,27303:4,27307:8}[q.seed]
    b,s,F,C,x,y,p=fixture(q.seed,d,groups=20)
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='normalized_gap',engine='union').proof
    plans=tuple(ProgressiveSetRequest(x[i],y[i//4*4:i//4*4+4],18+i//4,2*4*d*(4 if i%2 else 8),policy='adaptive'if i%2==0 else'fixed_query')for i in (0,4,1,5,2,6,3,7))
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t=time.perf_counter()
    if q.arm=='separate':
        results=tuple(progressive_current_interval_set(b,proof=cal,**{k:getattr(z,k)for k in z.__dataclass_fields__})for z in plans)
        calls=sum(z.source_calls for z in results);rb=sum(z.source_bytes for z in results)
    else:
        batch=batch_progressive_current_interval_set(b,proof=cal,requests=plans);results=tuple(z.result for z in batch.items)
        calls=batch.source_calls;rb=batch.source_bytes
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(seed=q.seed,facets=d,arm=q.arm,before_rss_kib=before,peak_rss_kib=after,elapsed_ms=(time.perf_counter()-t)*1000,
        source_calls=calls,source_bytes=rb,bindings=tuple(z.binding_sha for z in results))))
if __name__=='__main__':main()
