"""One current calibrated proof with explicit producer rounds, controlled actual HKB."""
import json,time
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .pooled_current_interval_set import pooled_lift_current_interval_set
from .current_progressive_interval_set import progressive_current_interval_set

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20)
            m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
            for mode in ('rank','gap','normalized_gap'):
                cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=mode,engine='union').proof
                for i in (0,4):
                    j=i//4*4;q=x[i];targets=y[j:j+4];args=dict(proof=cal,query=q,candidates=targets,query_group=18+i//4)
                    exact=project_current_contrastive_set(b,**args,engine='union')
                    for cap in (4,8):
                        t=time.perf_counter();bulk=pooled_lift_current_interval_set(b,**args,depths=((cap,)*d,)*4).result;ms=(time.perf_counter()-t)*1000
                        assert set(bulk.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(bulk.possible)
                        rows.append(dict(seed=seed,facets=d,mode=mode,query=i,cap=cap,policy='fixed_bulk',exact_size=len(exact.candidates),converged=bulk.exact_numeric_set,possible=len(bulk.possible),guaranteed=len(bulk.guaranteed_numeric_inclusion),logical_bits=bulk.ranking.logical_cell_bits,
                            cell_wire_bytes=bulk.ranking.cell_wire_bytes,command_bytes=0,source_calls=bulk.source_calls,source_bytes=bulk.source_bytes,elapsed_ms=ms))
                        for policy in ('adaptive','fixed_query'):
                            t=time.perf_counter();v=progressive_current_interval_set(b,**args,budget_bits=2*4*d*cap,policy=policy,round_width=8);ms=(time.perf_counter()-t)*1000
                            assert set(v.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(v.possible)and v.source_calls==exact.source_calls==149
                            if v.exact_numeric_set:assert v.possible==exact.candidates
                            rows.append(dict(seed=seed,facets=d,mode=mode,query=i,cap=cap,policy=policy,exact_size=len(exact.candidates),converged=v.exact_numeric_set,possible=len(v.possible),guaranteed=len(v.guaranteed_numeric_inclusion),logical_bits=v.logical_cell_bits,
                                cell_wire_bytes=v.cell_wire_bytes,command_bytes=len(v.round_wire),source_calls=v.source_calls,source_bytes=v.source_bytes,elapsed_ms=ms))
            print(seed,d,file=__import__('sys').stderr,flush=True)
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
