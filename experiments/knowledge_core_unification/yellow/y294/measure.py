"""Actual Y272 paired receipt batch acquisition, exact baseline and atomic rollback."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y286.measure import reject
from ..y268.audit import decode
from ..y276.bank import canonical,digest
from ..y279.identify import collect
from ..y291.qualified_archive import Archive
from .batch import BatchArchive,qualified_many

def run(path):
    d=json.loads(path.read_text());c=d['capture'];seed=c['seed'];_,checks=collect(d);assert not checks['refused']
    w=world(seed+20000,36);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    groups={}
    for r in c['rows']:groups.setdefault(r['source'],[]).append(r)
    keys=[(*HOME,'sense','agent',s,'patient') for s in list(groups)[:-1]]
    verified,_=qualified_many(m,keys);ops=[]
    for k in keys:
        p,pins=qualified(m,k);assert (p,pins)==verified[k] and (p,pins)==qualified(large,k)
        records=[]
        for r in groups[k[5]]:
            assert canonical(pins)==canonical(r['pins'])
            meta=dict(owner=c['owner_pin'],source=k[5],encoder=c['encoder']['sha256'],clock=c['clock'],split=r['split'],cue=r['cue'],gains=r['gains'],sign=r['sign'],pins=r['pins'])
            pin=digest(canonical([meta,r['raw']['sha256'],r['vectors']['sha256'],r['winners']]))
            records.append((meta,decode(r['raw']),decode(r['vectors']),np.array(r['winners'],dtype='u1'),pin))
        ops.append((k,0,p,pins,records))
    times={'sequential':[],'batch':[]}
    for rep in range(3):
        for kind in (('sequential','batch') if rep%2==0 else ('batch','sequential')):
            if kind=='sequential':
                a=Archive(m,c['owner_pin'],c['encoder']['sha256']);t=time.perf_counter();ids={op[0]:a.admit(*op,expected_root=a.root) for op in ops}
            else:
                b=BatchArchive(m,c['owner_pin'],c['encoder']['sha256']);t=time.perf_counter();q=b.admit_many(ops,expected_root=b.root)
            times[kind].append(time.perf_counter()-t)
        assert ids==q['records'] and a.root==b.root and a._sigs==b._sigs
    req=[];expected=[]
    for k,_,_,_,rs in ops:
        for i,(_,raw,gated,counts,_) in zip(ids[k],rs,strict=True):
            for tick in range(len(counts)):req.append((k,i,tick));expected.append((raw[tick],gated[tick],counts[tick]))
    ap,bp=a.issue(),b.issue();n=0
    for v,z,(x,y,count) in zip(a.read(req,ap),b.read(req,bp),expected,strict=True):
        np.testing.assert_array_equal(v.raw.view('<u4'),x.view('<u4'));np.testing.assert_array_equal(z.raw.view('<u4'),x.view('<u4'))
        np.testing.assert_array_equal(v.gated.view('<u4'),y.view('<u4'));np.testing.assert_array_equal(z.gated.view('<u4'),y.view('<u4'));assert z.winners==v.winners==count and not z.new_fact_authority;n+=384
    # Stage valid revisions of many existing sources, then fail late on duplicate trajectory.
    bad=[(k,1,p,pins,rs) for k,_,p,pins,rs in ops];last=bad[-1];bad[-1]=(*last[:4],[*last[4],last[4][-1]])
    root=b.root;sigs=b._sigs.copy();r=reject(lambda:b.admit_many(bad,expected_root=root));assert b.root==root and b._sigs==sigs
    for x,y in zip(a.read(req,ap),b.read(req,bp),strict=True):np.testing.assert_array_equal(x.raw,y.raw);np.testing.assert_array_equal(x.gated,y.gated)
    # Same-value revision for one actual source revokes exactly its affected archive.
    s=keys[0][5];w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0);m=m.refresh()
    assert a.refresh(m)==b.refresh(m) and a.root==b.root
    pa,pb=a.issue(),b.issue();after=[x for x in req if x[0]!=keys[0]]
    r+=reject(lambda:b.read([req[0]],pb))
    for x,y in zip(a.read(after,pa),b.read(after,pb),strict=True):np.testing.assert_array_equal(x.raw,y.raw);np.testing.assert_array_equal(x.gated,y.gated)
    return dict(seed=seed,sources=len(keys),trajectories=q['trajectories'],decoded_pages=q['decoded_pages'],bitwise_coordinates=n,rollback_preserved_coordinates=n,revision_preserved_coordinates=len(after)*384,refusals=r,times=times,median={k:statistics.median(v) for k,v in times.items()})
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(v) for v in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
