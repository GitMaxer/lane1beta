"""Controlled actual source-current HKB, G131 locked equal-output query batching."""
import argparse,json,time
from ..hkb.body import KnowledgeBody
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .current_progressive_interval_set import progressive_current_interval_set
from .batch_current_progressive_set import ProgressiveSetRequest,batch_progressive_current_interval_set

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=(27301,27303,27307),required=True);a=parser.parse_args()
    rows=[];original=KnowledgeBody.read
    for d in (2,4,8):
        b,s,F,C,x,y,p=fixture(a.seed,d,groups=20);raw=b.dumps()
        m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
        for mode in ('rank','gap','normalized_gap'):
            cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=mode,engine='union').proof
            # First four interleave two disjoint held groups; eight share the same target packet inventory within each group.
            order=(0,4,1,5,2,6,3,7)
            plans=tuple(ProgressiveSetRequest(x[i],y[(i//4)*4:(i//4)*4+4],18+i//4,2*4*d*(4 if i%2 else 8),policy='adaptive'if i%2==0 else'fixed_query')for i in order)
            obs=[0]
            def counted(self,packet):
                if self is b:obs[0]+=1
                return original(self,packet)
            KnowledgeBody.read=counted
            try:
                baseline=[]
                for q in plans:
                    obs[0]=0;t=time.perf_counter();v=progressive_current_interval_set(b,proof=cal,**{k:getattr(q,k)for k in q.__dataclass_fields__});ms=(time.perf_counter()-t)*1000
                    assert obs[0]==v.source_calls
                    baseline.append((v,ms))
                for n in (4,8):
                    obs[0]=0;t=time.perf_counter();r=batch_progressive_current_interval_set(b,proof=cal,requests=plans[:n]);ms=(time.perf_counter()-t)*1000
                    assert r.status=='complete' and tuple(z.result for z in r.items)==tuple(v for v,_ in baseline[:n])
                    assert obs[0]==r.source_calls and r.source_calls==r.shared_source_calls+sum(z.actual_new_source_calls for z in r.items)
                    assert r.source_bytes==r.shared_source_bytes+sum(z.actual_new_source_bytes for z in r.items)
                    v=baseline[:n]
                    rows.append(dict(seed=a.seed,facets=d,mode=mode,plans=n,exact_results=n,exact_sets=sum(z.result.exact_numeric_set for z in r.items),
                        standalone_calls=sum(z.source_calls for z,_ in v),standalone_bytes=sum(z.source_bytes for z,_ in v),standalone_ms=sum(ms for _,ms in v),
                        batch_calls=r.source_calls,batch_bytes=r.source_bytes,batch_ms=ms,shared_calls=r.shared_source_calls,shared_bytes=r.shared_source_bytes,
                        actual_new_calls=tuple(z.actual_new_source_calls for z in r.items),actual_new_bytes=tuple(z.actual_new_source_bytes for z in r.items),
                        cell_bits=sum(z.result.logical_cell_bits for z in r.items),round_wire_bytes=sum(len(z.result.round_wire)for z in r.items),
                        binding_sha=tuple(z.result.binding_sha for z in r.items),proof_sha=cal.binding_sha,
                        source_dependency_counts=tuple(len(z.residual_and_plan_dependencies)for z in r.items)))
            finally:KnowledgeBody.read=original
            assert b.dumps()==raw
            print(a.seed,d,mode,file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(rows=rows),indent=2))
if __name__=='__main__':main()
