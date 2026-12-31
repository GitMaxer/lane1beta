import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y374.resolver import Resolver as Scalar
from .index import Resolver,scan

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];names=m['subjects'];arm='address' if 'address' in c['arms'] else 'static';a=c['arms'][arm];w=world(seed+20000,len(names)+4);mem=HKB.acquire(w.body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256']
    keys={s:(*HOME,'sense','agent',s,'patient') for s in names};train={k:[] for k in keys.values()}
    for part in ('old','new'):
        for r in a['phases'][part]['training']:
            s=r['source'];p,ps=qualified(mem,keys[s]);assert p==r['proof'];train[keys[s]].append(r['ids'])
    t=time.perf_counter();scalar=Scalar(mem,train);ts=time.perf_counter()-t;t=time.perf_counter();batch=Resolver(mem,train);tb=time.perf_counter()-t
    assert scalar._signatures==batch._signatures and scalar._seal==batch._seal
    rq=[];held=a['phases']['new']['read']
    for r in held:
        s=r['source'];t=tuple(r['ids']);rq.extend(((t,None),(t,keys[s])))
        other=next(j for j in held if j['source']!=s);rq.append((t+tuple(other['ids']),None))
        for sig in scalar._signatures:
            if sig.key==keys[s]:
                i=t.index(sig.span[0]);stop=i+len(sig.span);rq.append((t[:stop]+(2**31-1,)+t[stop:],None))
    rq.extend((tuple(r['ids']),None) for r in m['cal'])
    def sread():return tuple(scalar.route(t,exclude=e) for t,e in rq)
    def bread():return batch.route_many(rq)
    S=sread();B=bread();assert S==B
    times={}
    for k,f in (('scalar',sread),('batch',bread)):
        tt=[]
        for _ in range(3):t=time.perf_counter();z=f();tt.append(time.perf_counter()-t);assert z==B
        times[k]=float(np.median(tt))
    sample=next(iter(batch._index));old=batch._index[sample];batch._index[sample]=()
    try:bread()
    except ValueError:pass
    else:raise AssertionError('corrupt derived index accepted')
    batch._index[sample]=old;assert bread()==B
    s=names[-1];w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
    try:bread()
    except ValueError:pass
    else:raise AssertionError('stale memory accepted')
    mem=mem.refresh();assert scalar.refresh(mem)==batch.refresh(mem)==1;assert sread()==bread()
    return dict(seed=seed,arm=arm,requests=len(rq),accepted=sum(v is not None for v in B),signature_count=len(scalar._signatures)+1,training_seconds={'scalar':ts,'indexed':tb},read_seconds=times,speed=times['scalar']/times['batch'],exact=True,new_physical_ticks=0)
def scale(n):
    index={(100,200,i,300):(i,) for i in range(n)};lengths=(4,);rng=np.random.default_rng(n+38001)
    qs=[(1,2,100,200,int(i),300,3,4) for i in rng.integers(0,n,128)]
    def brute():
        out=[]
        for t in qs:
            h=[]
            for span,ids in index.items():
                for j in range(len(t)-len(span)+1):
                    if t[j:j+len(span)]==span:h.extend((i,j) for i in ids)
            out.append(h)
        return out
    def indexed():return [scan(t,index,lengths) for t in qs]
    a=time.perf_counter();x=brute();ts=time.perf_counter()-a;a=time.perf_counter();y=indexed();tb=time.perf_counter()-a;assert x==y
    return dict(n=n,queries=len(qs),seconds={'brute':ts,'indexed':tb},speed=ts/tb,exact=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='*',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--scale',action='store_true');a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res,flush=True)
    data=dict(actual=res,generated=[scale(n) for n in (256,4096,32768)] if a.scale else [])
    a.out.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
