"""Actual source-factor checkpoint lifecycle numerical and exact replay audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y332.geometry import feature
from ..y338.gateway import target
from ..y360.monotone import update
from ..y367.factor import Factor
from .store import Store

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];arm='address' if 'address' in c['arms'] else 'static';ac=c['arms'][arm];groups=m['groups'];n=len(m['anchors'])+len(m['subjects'])
    w=world(seed+20000,n);body=w.body;mem=HKB.acquire(body,('sense',),width=256,seed=seed);large=HKB.acquire(body,('sense',),width=512,seed=seed);assert mem.generation==m['memory256']
    keys={s:(*HOME,'sense','agent',s,'patient') for s in (*m['anchors'],*m['subjects'])};labels={}
    for s,k in keys.items():
        p,ps=qualified(mem,k);assert (p,ps)==qualified(large,k) and p==m['truth'][s]['proof'] and canonical(ps)==canonical(m['truth'][s]['pins'])
        labels[s]=target(factual(body,_probe(k)).paired);np.testing.assert_array_equal(labels[s],m['truth'][s]['target'])
    g=Store(mem,m['owner']+':'+arm,stride=8);direct=Factor(256,32);M=np.zeros((256,32));hist=[];targets=[];events=[];coords=0;diff=0.;readmax=0.
    def feat(r):
        z=r['rows'][r['first']];assert z['current_events']>0
        return feature(unpack(z['lanes']['basal']),'centered'),z
    for part in ('old','new'):
        for r in ac['phases'][part]['training']:
            s=r['source'];k=keys[s];p,ps=qualified(mem,k);assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
            x,z=feat(r);physical=digest(canonical([g._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
            g.admit(k,p,ps,z['tick'],physical,x,expected_root=g.root);direct.add(x,labels[s]);M,_=update(M,x,labels[s],hist,targets);hist.append(x);targets.append(labels[s])
            np.testing.assert_array_equal(direct.dense,g.state);coords+=M.size;diff=max(diff,float(np.max(abs(M-g.state))));events.append((s,k,p,ps,z['tick'],physical,x,labels[s]))
    checkpoint=sum(v.data.nbytes for v in g._cp.values());dense_bytes=len(g._cp)*256*32*8;reads=0;plan=g.issue()
    for r in ac['phases']['new']['read']:
        s=r['source'];x,z=feat(r);p=g.predict(keys[s],x,plan);np.testing.assert_array_equal(p,direct.predict(x));readmax=max(readmax,float(np.max(abs(p-x@M))));reads+=1
    refusals=0;actions=[]
    def deny(f):
        nonlocal refusals
        try:f()
        except (ValueError,AssertionError):refusals+=1;return
        raise AssertionError('stale or absent accepted')
    def rebuild(mem):
        nonlocal coords,diff
        F=Factor(256,32);A=np.zeros_like(M);xs=[];ys=[];retained=[]
        for s,k,p,ps,t,physical,x,y in events:
            try:current,_=qualified(mem,k)
            except (ValueError,AssertionError):continue
            if current!=p:continue
            F.add(x,y);A,_=update(A,x,y,xs,ys);xs.append(x);ys.append(y);retained.append(s)
        np.testing.assert_array_equal(F.dense,g.state);np.testing.assert_array_equal(F.C,g._factor.C);np.testing.assert_array_equal(F.span.basis,g._factor.span.basis);coords+=M.size;diff=max(diff,float(np.max(abs(A-g.state))))
        assert retained==[e.key[5] for e in g._events]
        return F.dense
    a0=g.state
    for kind,s in (('unrelated_revision',m['anchors'][0]),('late_same_value_revision',groups['new'][-1]),('old_withdrawal',groups['old'][3])):
        oldplan=g.issue()
        if 'revision' in kind:body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
        else:
            _,ps=qualified(mem,keys[s]);body.revoke(ps[0])
        deny(lambda:g.predict(keys[groups['old'][0]],hist[0],oldplan));mem=mem.refresh();r=g.refresh(mem)
        deny(lambda:g.predict(keys[groups['old'][0]],hist[0],oldplan));A=rebuild(mem)
        if kind=='unrelated_revision':
            assert r['replayed']==0 and r['revoked_events']==0;np.testing.assert_array_equal(A,a0)
        else:
            assert r['revoked_events']==2
            original=next(e for e in events if e[0]==s);_,k,p,ps,t,physical,x,y=original
            deny(lambda:g.predict(k,x,g.issue()));deny(lambda:g.admit(k,p,ps,g._watermark+1,physical,x,expected_root=g.root))
            if kind=='late_same_value_revision':
                newp,newps=qualified(mem,k);assert newp!=p;deny(lambda:g.admit(k,newp,newps,g._watermark+1,physical,x,expected_root=g.root))
        actions.append(dict(kind=kind,**r))
    assert diff<=1e-10 and readmax<=1e-10
    return dict(seed=seed,arm=arm,source_admissions=len(events),exact_factor_coordinates=coords,reference_max_difference=diff,held_reads=reads,held_read_max_difference=readmax,checkpoint_bytes=checkpoint,dense_checkpoint_bytes=dense_bytes,refusals=refusals,actions=actions,qualified=True,new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
