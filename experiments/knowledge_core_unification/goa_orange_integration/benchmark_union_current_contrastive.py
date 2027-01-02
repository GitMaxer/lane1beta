"""Actual repeated chart union preflight vs exact G103 with same source calls."""
import json,time,statistics
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive
from .union_current_contrastive import union_rank_current_contrastive

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20)
            m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
            for n in (4,16,36):
                residual=C[12:12+n];q=tuple(ContrastiveRankRequest(z.left,tuple(a.right for a in residual if a.group==z.group))for z in residual)
                q=(*q,ContrastiveRankRequest(x[0],y[:4]));times={'legacy':[],'union':[]}
                for rep in range(3):
                    for mode in ('legacy','union')if rep%2==0 else('union','legacy'):
                        t=time.perf_counter()
                        if mode=='legacy':old=batch_rank_current_contrastive(b,proof=m,requests=q)
                        else:new=union_rank_current_contrastive(b,proof=m,requests=q)
                        times[mode].append((time.perf_counter()-t)*1000)
                    assert new.batch==old and new.engine=='union'
                rows.append(dict(seed=seed,facets=d,requests=len(q),actual_reads=old.source_calls,actual_source_bytes=old.source_bytes,legacy_ms=statistics.median(times['legacy']),union_ms=statistics.median(times['union']),exact=len(q)*3))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
