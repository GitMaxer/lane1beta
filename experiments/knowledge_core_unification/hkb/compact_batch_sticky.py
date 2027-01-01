"""Incremental sticky allocation after structural changes; matched pooled/control."""
import json
from pathlib import Path
from .compact_batch_benchmark import make,FlatTracked,source_truth,check,timed
from .compact_batch import SourceTracker,CompactGeneration,FactorCache
from .bound_world import report
from .hybrid_benchmark import key

def run(seed,n):
    body,states,places,receipts=make(seed,n,'skew');tracker=SourceTracker(body);ids=list(states);keys=tuple(key(w,places[w])for w in ids)
    budget=n*4096+65536;models={};initial={}
    # Sticky begins byte-for-byte identical geometry and source fields to a
    # pooled planner, but refuses global repack after a local structural edit.
    for name in ('sticky','context'):
        m,t=timed(lambda:CompactGeneration.acquire(tracker,('sense',),seed,budget,2*budget,locality=name))
        models[name]=m;initial[name]=dict(t,stats=dict(m._stats),allocation=m.allocation(),planner=m._layout_cache.accounting())
    m,t=timed(lambda:FlatTracked(tracker,seed));models['flat']=m;initial['flat']=dict(t,stats=dict(scanned=m.scanned,source_checks=m.source_checks),allocation=m.allocation())
    phases=[];factors={x:FactorCache(8<<20)for x in ('sticky','context')}
    # Three distinct deletions plus mask growth; no future target reads at planning.
    for i,who in enumerate((ids[1],ids[n//2],ids[-1],ids[n//3])):
        if i<3:
            for receipt in receipts[who]:tracker.revoke(receipt)
        else:
            state=dict(states[who]);state[42]=(.2,.3,.5)
            for g in ('red','blue'):tracker.write(report('obs-'+who,g,who,state,revision=1,place=places[who]),expected_prior=0)
        rows={}
        for name,old in list(models.items()):
            m,t=timed(old.refresh);models[name]=m
            stats=dict(m._stats)if name!='flat'else dict(scanned=m.scanned,source_checks=m.source_checks,reused=m.reused)
            read=m.read_batch if name=='flat'else lambda ks:m.read_batch(ks,factors[name])
            rows[name]=dict(t,stats=stats,allocation=m.allocation())
        tracker.prune(tracker.tip);truth=source_truth(body,keys)
        for name,m in models.items():
            read=m.read_batch if name=='flat'else lambda ks:m.read_batch(ks,factors[name])
            def audit():
                counts=[0,0]
                for start in range(0,n,16):
                    ks=keys[start:start+16];p,q=check(ks,read(ks),truth);counts[0]+=p;counts[1]+=q
                return counts
            counts,t=timed(audit);rows[name].update(audit=counts,read=t,factors=factors[name].accounting()if name!='flat'else {})
        phases.append(dict(step=i,who=who,results=rows))
        print(seed,n,i,[(k,v['stats'],round(v['ms'],2))for k,v in rows.items()],flush=True)
    return dict(seed=seed,n=n,initial=initial,phases=phases,journal_bytes=len(body.dumps()))
if __name__=='__main__':
    out=[run(21623,120),run(21631,300)]
    Path(__file__).with_name('compact_batch_sticky_results.json').write_text(json.dumps(out,indent=2)+'\n')
