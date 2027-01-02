"""Actual controlled HKB candidate-set requalification, held shift diagnostic."""
import argparse,json,time,statistics
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--engine',choices=('legacy','union'),default='legacy');engine=parser.parse_args().engine
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4):
            for shift in (1.,8.):
                b,s,F,C,x,y,p=fixture(seed,d,groups=20,held_shift=shift)
                a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1))
                for n in (4,9):
                    residual=C[12:12+4*n]
                    for mode in ('rank','gap','normalized_gap'):
                        t=time.perf_counter();cal=calibrate_current_contrastive_set(b,orientation=a.proof,residual=residual,mode=mode,engine=engine)
                        fit_ms=(time.perf_counter()-t)*1000;assert cal.proof
                        covered=0;top1=0;actor={};selected=0;full=0;calls=0;bytes_=0;ms=[]
                        for i,q in enumerate(x):
                            j=(i//4)*4;targets=y[j:j+4];group=18+i//4
                            t=time.perf_counter();v=project_current_contrastive_set(b,proof=cal.proof,query=q,candidates=targets,query_group=group,engine=engine)
                            ms.append((time.perf_counter()-t)*1000);hit=y[i].anchor in v.candidates
                            covered+=hit;actor[group]=actor.get(group,True)and hit
                            top1+=v.ranking.numeric_order[0]==y[i].anchor;selected+=len(v.candidates);full+=(len(v.candidates)==4);calls+=v.source_calls;bytes_+=v.source_bytes
                        rows.append(dict(seed=seed,facets=d,held_shift=shift,residual_groups=n,policy=mode,top1=top1,coverage=covered,actor_covered=sum(actor.values()),actor_count=len(actor),
                             held=len(x),selected=selected,full=full,cal_status=cal.status,threshold=cal.proof.calibration.threshold,cal_reads=cal.source_calls,cal_ms=fit_ms,projection_reads=calls,projection_source_bytes=bytes_,median_projection_ms=statistics.median(ms)))
    print(json.dumps({'engine':engine,'rows':rows},indent=2))
if __name__=='__main__':main()
