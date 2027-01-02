"""Actual controlled current HKB finite-set lift and pooled qualification."""
import json,time
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .current_interval_candidate_set import lift_current_interval_set
from .pooled_current_interval_set import pooled_lift_current_interval_set
from dataclasses import replace
def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20);m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
            for mode in ('rank','gap','normalized_gap'):
                cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=mode,engine='union').proof
                for i in (0,4):
                    j=(i//4)*4;q=x[i];targets=y[j:j+4];args=dict(proof=cal,query=q,candidates=targets,query_group=18+i//4)
                    exact=project_current_contrastive_set(b,**args,engine='union')
                    for depth in (0,2,4,8,12):
                        cfg=dict(args,depths=((depth,)*d,)*4)
                        t=time.perf_counter();old=lift_current_interval_set(b,**cfg);old_ms=(time.perf_counter()-t)*1000
                        t=time.perf_counter();v=pooled_lift_current_interval_set(b,**cfg);new_ms=(time.perf_counter()-t)*1000
                        z=v.result
                        assert v.engine=='pooled' and replace(z,source_calls=old.source_calls,source_bytes=old.source_bytes)==old
                        assert set(z.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(z.possible)
                        rows.append(dict(seed=seed,facets=d,policy=mode,query=i,depth=depth,exact_size=len(exact.candidates),possible=len(z.possible),guaranteed=len(z.guaranteed_numeric_inclusion),converged=z.exact_numeric_set,baseline_calls=old.source_calls,pooled_calls=z.source_calls,
                            baseline_bytes=old.source_bytes,pooled_bytes=z.source_bytes,baseline_ms=old_ms,pooled_ms=new_ms,cell_bits=z.ranking.logical_cell_bits))
            print(seed,d,file=__import__('sys').stderr,flush=True)
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
