"""Controlled HKB: distinct directed context metrics with one current support, pooled baseline."""
import argparse,json,time
from ..hkb.body import KnowledgeBody
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set
from .multi_calibrated_progressive_context import CalibratedProgressiveContext
from .multi_orientation_progressive_context import batch_multi_orientation_progressive_sets

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(27501,27503,27507),required=True);a=parser.parse_args()
    rows=[];original=KnowledgeBody.read
    for d in (2,4,8):
        b,s,F,C,x,y,p=fixture(a.seed,d,groups=20);raw=b.dumps()
        # Both independent held groups, distinct quota and policy per request.
        plans=tuple(ProgressiveSetRequest(x[i],y[i//4*4:i//4*4+4],18+i//4,2*4*d*(4 if i%2 else 8),policy='adaptive'if i%2==0 else'fixed_query')for i in (0,4,1,5))
        contexts=[]
        for mode,cal in zip(('raw_diagonal','cross_diagonal','cross_full'),('rank','gap','normalized_gap'),strict=True):
            m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode=mode,regs=(.001,.01,.1)).proof
            contexts.append(CalibratedProgressiveContext(mode,calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=cal,engine='union').proof,plans))
        contexts=tuple(contexts)
        observed=[0]
        def counted(self,packet):
            if self is b:observed[0]+=1
            return original(self,packet)
        KnowledgeBody.read=counted
        try:
            base=[]
            for c in contexts:
                observed[0]=0;t=time.perf_counter();v=batch_progressive_current_interval_set(b,proof=c.proof,requests=c.requests);ms=(time.perf_counter()-t)*1000
                assert v.status=='complete' and observed[0]==v.source_calls
                base.append((v,ms))
            observed[0]=0;t=time.perf_counter();r=batch_multi_orientation_progressive_sets(b,contexts=contexts);ms=(time.perf_counter()-t)*1000
            assert r.status=='complete' and r.residual_rank_batches==3 and r.models_derived==3 and observed[0]==r.source_calls
            assert r.source_calls==r.model_source_calls+sum(z.actual_new_source_calls for z in r.contexts)
            assert r.source_bytes==r.model_source_bytes+sum(z.actual_new_source_bytes for z in r.contexts)
            for x0,(x1,_)in zip(r.contexts,base,strict=True):
                assert tuple(z.result for z in x0.items)==tuple(z.result for z in x1.items)
                assert (x0.standalone_equivalent_source_calls,x0.standalone_equivalent_source_bytes)==(x1.source_calls,x1.source_bytes)
            rows.append(dict(seed=a.seed,facets=d,contexts=len(contexts),plans_total=len(contexts)*len(plans),
                exact_results=sum(len(z.items)for z in r.contexts),actual_calls=r.source_calls,actual_bytes=r.source_bytes,
                baseline_calls=sum(z.source_calls for z,_ in base),baseline_bytes=sum(z.source_bytes for z,_ in base),
                actual_ms=ms,baseline_ms=sum(ms for _,ms in base),model_calls=r.model_source_calls,model_bytes=r.model_source_bytes,
                residual_rank_batches=r.residual_rank_batches,models_derived=r.models_derived,derived_coefficient_bytes=r.derived_coefficient_bytes,context_actual_calls=tuple(z.actual_new_source_calls for z in r.contexts),
                context_calibrations=tuple(z.requested_calibration_sha for z in r.contexts),
                context_bindings=tuple(tuple(v.result.binding_sha for v in z.items)for z in r.contexts)))
        finally:KnowledgeBody.read=original
        assert b.dumps()==raw
        print(a.seed,d,file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(rows=rows),indent=2))
if __name__=='__main__':main()
