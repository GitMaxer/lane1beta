import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y338.gateway import CurrentM
from ..y350.relation import world,key,centered,PLACES
from .gateway import BatchComposition,CTX

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,truth=world(seed)
    mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];base=CurrentM(mem,m['owner']+':factor')
    paired=m['groups']['paired'];held=m['groups']['held'];features={k:{} for k in ('A',*CTX)};pins={k:{} for k in features}
    def observed(r):
        assert r['first'] is not None
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k)
        assert p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=r['rows'][r['first']];assert np.any(unpack(z['sources'])>=0)
        x=centered(unpack(z['lanes']['basal']),seed,'factor',ctx);assert x is not None
        physical=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        return s,ctx,k,p,ps,z,x,physical
    for r in ac['trainA']:
        s,ctx,k,p,ps,z,x,physical=observed(r);base.admit(k,p,ps,z['tick'],physical,x,expected_root=base.root)
        features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical)
    np.testing.assert_array_equal(base.state,unpack(ac['operator']))
    for ctx in CTX:
        for r in ac['other'][ctx]:
            s,ctx,k,p,ps,z,x,physical=observed(r);features[ctx].setdefault(s,[]).append(x);pins[ctx].setdefault(s,[]).append(physical)
    g=BatchComposition(mem,base)
    for ctx in CTX:
        for s in paired:
            ap,aps=qualified(mem,key(s,'A'));bp,bps=qualified(mem,key(s,ctx))
            g.admit(s,ctx,ap,bp,aps,bps,digest(canonical([pins['A'][s],pins[ctx][s]])),features['A'][s],features[ctx][s],expected_root=g.root)
    requests=[];native=[]
    for r in ac['read']:
        if r['context'] not in ('D','E') or r['source'] not in held:continue
        s,ctx,k,p,ps,z,x,physical=observed(r);requests.append((s,ctx,x,p,ps,physical));native.append(r['predictions']['native'])
    # Deterministic interleaving forces preservation of original row order.
    order=np.random.default_rng(seed+57).permutation(len(requests));requests=[requests[i] for i in order];native=np.asarray(native)[order]
    def scalar():
        z=np.empty((len(requests),32))
        for ctx in ('D','E'):
            plan=g.issue(ctx)
            for i,(s,c,x,p,ps,physical) in enumerate(requests):
                if c==ctx:z[i]=g.predict(s,c,x,plan,capture_proof=p,capture_pins=ps,physical_pin=physical)
        return z
    def batch():
        return g.predict_many(requests,g.issue_many(('D','E')))
    S=scalar();B=batch();assert g._span_builds==1
    np.testing.assert_allclose(S,B,atol=1e-12,rtol=0.);np.testing.assert_allclose(B,native,atol=1e-12,rtol=0.)
    times={}
    for name,f in (('scalar',scalar),('batch',batch)):
        tt=[]
        for _ in range(5):t=time.perf_counter();z=f();tt.append(time.perf_counter()-t);np.testing.assert_allclose(z,B,atol=1e-12,rtol=0.)
        times[name]=float(np.median(tt))
    assert g._span_builds==1;plan=g.issue_many(('D','E'));s,ctx,x,p,ps,physical=requests[-1];refused=[]
    def deny(label,f):
        try:f()
        except ValueError:refused.append(label);return
        raise AssertionError('bad peer accepted')
    deny('invalid peer',lambda:g.predict_many([*requests,(s,ctx,x,'invalid',ps,physical)],plan))
    deny('unopened context',lambda:g.predict_many([*requests,(s,'B',x,p,ps,physical)],plan))
    cache=g._cached;cache[1].flags.writeable=True;cache[1][0,0]+=1
    deny('corrupt span',lambda:g.predict_many(requests,plan));cache[1][0,0]-=1
    # Floating addition/subtraction may not recover exact original bytes; discard corrupt derived only.
    g._cached=None;np.testing.assert_allclose(g.predict_many(requests,plan),B,atol=1e-12,rtol=0.)
    body.write(report('obs-A-'+anchors[0],'red',anchors[0],truth[anchors[0],'A'],revision=1,place=PLACES['A']),expected_prior=0)
    deny('stale memory',lambda:g.predict_many(requests,plan));mem=mem.refresh();g.refresh(mem)
    deny('stale plan',lambda:g.predict_many(requests,plan));got=g.predict_many(requests,g.issue_many(('D','E')))
    np.testing.assert_allclose(got,B,atol=1e-12,rtol=0.);assert g._span_builds==3
    np.testing.assert_array_equal(base.state,unpack(ac['operator']))
    return dict(seed=seed,rows=len(requests),max_scalar_difference=float(np.max(abs(S-B))),max_native_difference=float(np.max(abs(B-native))),seconds=times,speed=times['scalar']/times['batch'],refused=refused,span_builds=g._span_builds,new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
