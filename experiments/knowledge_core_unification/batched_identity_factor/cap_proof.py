"""One exact 4096-distinct-source full donor capacity proof, not timing SOTA."""
import json,sys,time,resource
from benchmark import setup,factory,issue,digest
from batch_factor import h

def run():
    n=4096;dim=516;seed=9199;b,rows=setup(seed,dim,n,rich=True);assert len(b._active)==len(b._tags)==n
    modes=('stock','scalar_packed','batch','batch_single');out={};dig=set();hotdig=set();warm=[rows[(i*19+3)%n]for i in range(n)];t0=time.perf_counter_ns()
    for mode in modes:
        obj=factory(mode,b,seed,dim,n);obj.set_reference(*rows[0]);t=time.perf_counter_ns();cold=issue(obj,rows,mode,256);t1=time.perf_counter_ns();hot=issue(obj,warm,mode,256);t2=time.perf_counter_ns();d1,d2=digest(cold),digest(hot);dig.add(d1);hotdig.add(d2)
        stats=sum(len(v)for v in obj._cache.values())if mode=='stock'else obj.stats();out[mode]={'cold_sha':d1,'warm_sha':d2,'cold_ns':t1-t,'warm_ns':t2-t1,'logical_payload':stats}
        if mode=='batch':batch=obj
    assert len(dig)==len(hotdig)==1
    old=rows[-1];b.revoke(old[0].source_id,old[1]);before=batch.stats();stale=False
    try:batch.issue_many([rows[0],old])
    except ValueError:stale=True
    assert stale and before==batch.stats();assert len(b._active)==n-1
    return dict(seed=seed,dim=dim,distinct_current_source_records=n,positions_per_arm=n*2,exact=True,stale_batch_atomic=True,source_records_after_revocation=len(b._active),results=out,wall_ns=time.perf_counter_ns()-t0,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 x=run();open(sys.argv[1],'w').write(json.dumps(x,indent=2)+'\n');print(x)
