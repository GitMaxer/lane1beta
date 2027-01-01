"""Fresh-world locality stress: context-bound pages versus pooled bucket pages."""
import json
from pathlib import Path
from .compact_batch_benchmark import make,FlatTracked,source_truth,check,timed
from .compact_batch import SourceTracker,CompactGeneration,FactorCache
from .bound_world import report
from .hybrid_benchmark import key

def run(seed,n):
    body,states,places,receipts=make(seed,n,'skew');tracker=SourceTracker(body);ids=list(states);keys=tuple(key(w,places[w])for w in ids)
    models={};results={};budget=n*4096+65536
    for locality in ('bucket','context'):
        m,t=timed(lambda:CompactGeneration.acquire(tracker,('sense',),seed,budget,2*budget,locality=locality))
        models[locality]=m;results[locality]=dict(t,allocation=m.allocation(),stats=dict(m._stats),planner=m._layout_cache.accounting())
    m,t=timed(lambda:FlatTracked(tracker,seed));models['flat']=m;results['flat']=dict(t,allocation=m.allocation(),stats=dict(scanned=m.scanned,source_checks=m.source_checks))
    phases=[];revisions={w:0 for w in ids};factors={k:FactorCache(8<<20)for k in ('bucket','context')}
    for i,who in enumerate((ids[1],ids[n//2],ids[-1],ids[3],ids[n//3],ids[n//2])):
        if i in (2,4):
            for receipt in receipts[who]:tracker.revoke(receipt)
        else:
            revisions[who]+=1;states[who]={j:(p[1],p[2],p[0])for j,p in states[who].items()}
            for g in ('red','blue'):tracker.write(report('obs-'+who,g,who,states[who],revision=revisions[who],place=places[who]),expected_prior=revisions[who]-1)
        phase={}
        for name,old in list(models.items()):
            m,t=timed(old.refresh);models[name]=m
            stats=dict(m._stats)if name!='flat'else dict(scanned=m.scanned,source_checks=m.source_checks,reused=m.reused)
            phase[name]=dict(t,allocation=m.allocation(),stats=stats)
        tracker.prune(tracker.tip);truth=source_truth(body,keys)
        for name,m in models.items():
            read=m.read_batch if name=='flat'else lambda ks:m.read_batch(ks,factors[name])
            def audit():
                counts=[0,0]
                for start in range(0,n,16):
                    ks=keys[start:start+16];p,q=check(ks,read(ks),truth);counts[0]+=p;counts[1]+=q
                return counts
            counts,t=timed(audit);phase[name].update(audit=counts,read=t,factors=factors[name].accounting()if name!='flat'else {})
        phases.append(dict(step=i,who=who,results=phase))
        print(seed,n,i,[(k,v['stats'],round(v['ms'],2))for k,v in phase.items()],flush=True)
    return dict(seed=seed,n=n,initial=results,phases=phases,journal_bytes=len(body.dumps()))
if __name__=='__main__':
    out=[run(21601,120),run(21613,300)]
    Path(__file__).with_name('compact_batch_locality_results.json').write_text(json.dumps(out,indent=2)+'\n')
