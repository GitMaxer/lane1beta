"""One current third-group support across calibrated candidate queries."""
import argparse,json,time,statistics
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .batch_current_contrastive_set import CalibratedSetRequest,batch_project_current_contrastive_set

def comparable(r):return r.status,r.candidates,r.ranking,r.proof_sha,r.binding_sha
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--engine',choices=('legacy','union'),default='legacy');engine=parser.parse_args().engine
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20);m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1))
            proof=calibrate_current_contrastive_set(b,orientation=m.proof,residual=C[12:],mode='rank',engine=engine).proof
            for n in (2,4,8):
                requests=tuple(CalibratedSetRequest(q,y[(i//4)*4:(i//4)*4+4],18+i//4)for i,q in enumerate(x[:n]));times={'serial':[],'batch':[]}
                for rep in range(3):
                    for mode in ('serial','batch')if rep%2==0 else('batch','serial'):
                        t=time.perf_counter()
                        if mode=='serial':r=tuple(project_current_contrastive_set(b,proof=proof,query=q.query,candidates=q.candidates,query_group=q.query_group,engine=engine)for q in requests)
                        else:v=batch_project_current_contrastive_set(b,proof=proof,requests=requests,engine=engine)
                        times[mode].append((time.perf_counter()-t)*1000)
                    assert tuple(map(comparable,r))==tuple(map(comparable,v.results))
                rows.append(dict(seed=seed,facets=d,requests=n,serial_calls=sum(a.source_calls for a in r),batch_calls=v.source_calls,serial_bytes=sum(a.source_bytes for a in r),batch_bytes=v.source_bytes,
                      serial_ms=statistics.median(times['serial']),batch_ms=statistics.median(times['batch']),exact_ranks=3*n))
    print(json.dumps({'engine':engine,'rows':rows},indent=2))
if __name__=='__main__':main()
