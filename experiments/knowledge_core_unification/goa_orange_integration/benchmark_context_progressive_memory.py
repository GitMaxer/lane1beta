"""Isolated process RSS: separate already-pooled contexts versus one multi-context batch."""
import argparse,json,resource,time
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set
from .multi_calibrated_progressive_context import CalibratedProgressiveContext,batch_contextual_progressive_sets

def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=(27301,27303,27307),required=True);a.add_argument('--arm',choices=('separate','multi'),required=True);q=a.parse_args()
    d={27301:2,27303:4,27307:8}[q.seed]
    b,s,F,C,x,y,p=fixture(q.seed,d,groups=20)
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
    plans=tuple(ProgressiveSetRequest(x[i],y[i//4*4:i//4*4+4],18+i//4,2*4*d*(4 if i%2 else 8),policy='adaptive'if i%2==0 else'fixed_query')for i in (0,4,1,5))
    contexts=tuple(CalibratedProgressiveContext(mode,calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=mode,engine='union').proof,plans)for mode in ('rank','gap','normalized_gap'))
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t=time.perf_counter()
    if q.arm=='separate':
        results=tuple(batch_progressive_current_interval_set(b,proof=c.proof,requests=c.requests)for c in contexts)
        calls=sum(z.source_calls for z in results);rb=sum(z.source_bytes for z in results);bindings=tuple(tuple(v.result.binding_sha for v in z.items)for z in results)
    else:
        multi=batch_contextual_progressive_sets(b,contexts=contexts)
        calls=multi.source_calls;rb=multi.source_bytes;bindings=tuple(tuple(v.result.binding_sha for v in z.items)for z in multi.contexts)
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(seed=q.seed,facets=d,arm=q.arm,before_rss_kib=before,peak_rss_kib=after,elapsed_ms=(time.perf_counter()-t)*1000,
        source_calls=calls,source_bytes=rb,bindings=bindings)))
if __name__=='__main__':main()
