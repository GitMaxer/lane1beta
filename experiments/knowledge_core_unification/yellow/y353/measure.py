"""Actual source-qualified gateway scalar vs batch read."""
import argparse,json,time
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y338.gateway import CurrentM
from ..y340.relation import world,key,centered
from .gateway import BatchChart
def observed(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,*_=world(seed);mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];base=CurrentM(mem,m['owner']+':factor');paired=m['groups']['paired'];A={};B={};pinsA={};pinsB={}
    def feature(r):
        if r['first'] is None:return None,None
        z=r['rows'][r['first']];return centered(unpack(z['lanes']['basal']),seed,'factor',r['context']),z
    def pin(k,z):return digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
    for r in ac['trainA']:
        x,z=feature(r)
        if x is None:continue
        s=r['source'];k=key(s,'A');p,pins=qualified(mem,k);assert p==r['proof'] and canonical(pins)==canonical(r['pins']);receipt=pin(k,z)
        base.admit(k,p,pins,z['tick'],receipt,x,expected_root=base.root)
        if s in paired:A.setdefault(s,[]).append(x);pinsA.setdefault(s,[]).append(receipt)
    np.testing.assert_array_equal(base.state,unpack(ac['operator']))
    for r in ac['trainB']:
        x,z=feature(r)
        if x is None:continue
        s=r['source'];k=key(s,'B');p,pins=qualified(mem,k);assert p==r['proof'] and canonical(pins)==canonical(r['pins']);B.setdefault(s,[]).append(x);pinsB.setdefault(s,[]).append(pin(k,z))
    g=BatchChart(mem,base)
    for s in paired:
        ka,kb=key(s,'A'),key(s,'B');ap,apins=qualified(mem,ka);bp,bpins=qualified(mem,kb);g.admit(ka,kb,ap,bp,apins,bpins,digest(canonical([pinsA[s],pinsB[s]])),A[s],B[s],expected_root=g.root)
    plan=g.issue();requests=[];native=[]
    for r in ac['read']:
        if r['context']!='B':continue
        x,z=feature(r)
        if x is None:continue
        s=r['source'];a,b=key(s,'A'),key(s,'B');p,pins=qualified(mem,b);assert p==r['proof'] and canonical(pins)==canonical(r['pins'])
        requests.append((a,b,x,p,pins,pin(b,z)));native.append(r['predictions']['native'])
    def scalar():return np.stack([g.predict(a,b,x,plan,capture_proof=p,capture_pins=ps,physical_pin=receipt) for a,b,x,p,ps,receipt in requests])
    def batch():return g.predict_many(requests,plan)
    S=scalar();B0=batch();np.testing.assert_allclose(S,B0,atol=1e-10,rtol=0.);np.testing.assert_allclose(B0,native,atol=1e-10,rtol=0.)
    times={}
    for name,f in (('scalar',scalar),('batch',batch)):
        tt=[]
        for _ in range(3):t=time.perf_counter();z=f();tt.append(time.perf_counter()-t)
        times[name]=float(np.median(tt));np.testing.assert_allclose(z,B0,atol=1e-10,rtol=0.)
    a,b,x,p,ps,receipt=requests[-1]
    try:g.predict_many([*requests,(a,b,x,'invalid',ps,receipt)],plan)
    except ValueError:refuse=True
    else:raise AssertionError('bad peer accepted')
    np.testing.assert_array_equal(base.state,unpack(ac['operator']))
    return dict(seed=seed,rows=len(requests),max_scalar_difference=float(np.max(abs(S-B0))),max_native_difference=float(np.max(abs(B0-native))),seconds=times,speed=times['scalar']/times['batch'],mixed_invalid_refused=refuse,new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[observed(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
