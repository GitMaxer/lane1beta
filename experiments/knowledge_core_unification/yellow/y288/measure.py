"""Actual HKB bridge lifetime parity and explicit generated source-scale benchmark."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import Bridge,qualified
from ..y286 import measure as prior
from .incremental import IncrementalBridge,signatures,requalify
from ..y276.bank import canonical,digest

class DenseBatchBridge(IncrementalBridge):
    """Strong control: same batched page decode but requalify every active key."""
    def refresh(self,memory):
        self._signatures={}
        return super().refresh(memory)
def actual(path):
    ref=[];opt=[];dense=[]
    class Timed(Bridge):
        def refresh(self,memory):
            n=len({e['key'] for e in self._entries.values() if e['active']});t=time.perf_counter();z=super().refresh(memory)
            ref.append(dict(seconds=time.perf_counter()-t,fact_rechecks=n));return z
    class Fast(IncrementalBridge):
        def refresh(self,memory):
            t=time.perf_counter();z=super().refresh(memory);opt.append(dict(seconds=time.perf_counter()-t,**{k:z[k] for k in ('fact_rechecks','decoded_pages','reused_keys')}));return z
    class Dense(DenseBatchBridge):
        def refresh(self,memory):
            t=time.perf_counter();z=super().refresh(memory);dense.append(dict(seconds=time.perf_counter()-t,**{k:z[k] for k in ('fact_rechecks','decoded_pages','reused_keys')}));return z
    old=prior.Bridge
    try:
        prior.Bridge=Timed;a=prior.run(path)
        prior.Bridge=Fast;b=prior.run(path)
        prior.Bridge=Dense;c=prior.run(path)
    finally:prior.Bridge=old
    assert a==b==c
    return dict(seed=a['seed'],lifecycle=a,full=ref,dense_batch=dense,incremental=opt)

def scale(n):
    w=world(76000+n,n);m=Memory.acquire(w.body,('sense',),width=512,seed=12)
    names=list(w.states);tracked=names[:n*3//4];roles=('g',);u=np.eye(4);a=Bridge(m,'synthetic-scale',u,roles,capacity=n);b=IncrementalBridge(m,'synthetic-scale',u,roles,capacity=n);c=DenseBatchBridge(m,'synthetic-scale',u,roles,capacity=n)
    # Untimed fixture setup: batch factual qualification, same exact evidence
    # binding, followed by direct detached source storage. Do not duplicate
    # expensive initial acquisition only to benchmark refresh.
    rng=np.random.default_rng(42);keys=tuple((*HOME,'sense','agent',s,'patient') for s in tracked)
    verified,_=requalify(m,keys);assert all(verified.values())
    for k in keys:
        src=a._source(k);proof=verified[k];x=rng.normal(size=(2,4));y=x*.8
        rec=digest(canonical([proof,'synthetic transition shape','g']))
        a._roles['g'].replace(src,0,rec,x,y,expected_root=a.roots()['g'])
        a._entries[('g',src)]=dict(key=k,proof=proof,receipt=rec,revision=0,active=True)
    b._roles={'g':b._fork(a._roles['g'])};b._entries=a._entries.copy();b._signatures=signatures(m,keys)
    c._roles={'g':c._fork(a._roles['g'])};c._entries=a._entries.copy();c._signatures=b._signatures.copy()
    assert a.roots()==b.roots()
    rs=[];revisions={}
    for i,s in enumerate((names[-1],tracked[0],names[-2],tracked[-1],names[-1],tracked[1])):
        v=revisions.get(s,0)+1;revisions[s]=v
        w.body.write(report('obs-'+s,'red',s,w.states[s],revision=v),expected_prior=v-1);m=m.refresh()
        old=len({e['key'] for e in a._entries.values() if e['active']});times={}
        for z,label in ((a,'full'),(c,'batch'),(b,'inc')) if i%2==0 else ((b,'inc'),(c,'batch'),(a,'full')):
            t=time.perf_counter();r=z.refresh(m);times[label]=time.perf_counter()-t
            if label=='inc':fast=r
            elif label=='full':baseline=r
            else:dense=r
        assert baseline['roots']==fast['roots']==dense['roots'] and baseline['revoked']==fast['revoked']==dense['revoked']
        x=np.ones((4,4));q=a.predict(x,a.compile('g',.1));np.testing.assert_array_equal(q,b.predict(x,b.compile('g',.1)));np.testing.assert_array_equal(q,c.predict(x,c.compile('g',.1)))
        rs.append(dict(tracked=old,untracked=s not in tracked,full_s=times['full'],incremental_s=times['inc'],dense_batch_s=times['batch'],dense_batch_fact_rechecks=dense['fact_rechecks'],fact_rechecks=fast['fact_rechecks'],decoded_pages=fast['decoded_pages'],reused=fast['reused_keys']))
    return dict(sources=n,registered=len(tracked),runs=rs,full_median_s=statistics.median(v['full_s'] for v in rs),inc_median_s=statistics.median(v['incremental_s'] for v in rs),dense_batch_median_s=statistics.median(v['dense_batch_s'] for v in rs))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[actual(p) for p in a.paths];out=dict(actual=res,scale=[scale(n) for n in (128,512)])
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
