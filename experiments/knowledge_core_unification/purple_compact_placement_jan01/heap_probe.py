"""Fresh-process actual owner trace under matched total memory / work caps."""
import json,sys,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from .benchmark import Arm,schedule,operations,check,factual,_probe,key
from ..purple_compact_sole_jan01.heap_probe import retained,proc

def main(mode):
    gc.collect();tracemalloc.start();base=proc();a=Arm(mode,23091,96,'mixed');a.gate.combined_budget=1<<20
    def snapshot():
        gc.collect();m=proc();c=a.controller
        roots=(a.gate,a.cache,c,tuple(c.requests),tuple(c.revisions))if c else(a.gate,a.cache)
        return m|dict(heap=retained(*roots),allocation=a.allocation())
    cold=snapshot();tracemalloc.reset_peak()
    batches=schedule(a.states,a.places,23091,per=96)[96:192]
    ops,_=operations(a,96,23091);times=[];positive=negative=0;migrations=0
    for i,(_,ks)in enumerate(batches):
        start=perf_counter()
        if i in (0,48,72):a.update(ops[0 if i==0 else -2 if i==48 else -1][1])
        if a.controller:a.controller.observe(ks)
        truth={k:factual(a.body,_probe(k)).paired for k in ks if factual(a.body,_probe(k)).paired.rows}
        p,n=check(ks,a.read(ks),truth);positive+=p;negative+=n
        x=a.maintain()
        if x and x.get('migration')and x['migration']['status']=='migrated':migrations+=1
        times.append((perf_counter()-start)*1e3)
    warm=snapshot();keys=tuple(key(w,a.places[w])for w in a.states)
    truth={k:factual(a.body,_probe(k)).paired for k in keys if factual(a.body,_probe(k)).paired.rows};p,n=check(keys,a.gate.issued.read_batch(keys),truth)
    assert a.gate.issued.current();tracemalloc.stop()
    out=dict(mode=mode,seed=23091,base=base,cold=cold,warm=warm,positive=positive,negative=negative,audit_positive=p,audit_negative=n,migrations=migrations,trace_workload_ms=sum(times))
    Path(__file__).with_name('heap_'+mode+'.json').write_text(json.dumps(out,indent=2)+'\n');print(mode,positive,negative,p,n,warm['heap']['model_bytes'],warm['rss_kib'],migrations,flush=True)
if __name__=='__main__':main(sys.argv[1])
