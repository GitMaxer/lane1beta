"""Rebind exact physical transition receipts to recreated HKB source owner."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y279.identify import collect
from ..y281.measure import direct
from ..y276.bank import canonical,digest
from .bridge import Bridge,qualified
ANCHORS=(.35,.55,.75)

def reject(fn):
    try:fn()
    except (ValueError,AssertionError):return 1
    raise AssertionError('stale or invalid source accepted')
def run(path):
    d=json.loads(path.read_text());c=d['capture'];seed=c['seed'];rows,checks=collect(d);assert not checks['refused']
    w=world(seed+20000,36);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    raw={}
    for v in c['rows']:
        raw.setdefault((v['source'],v['gains'][1]),[]).append(v)
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));independent=set(names[:4]);train=set(names[4:])
    A=np.stack([r['z2']-r['z1'] for r in fit if r['source'] in independent]);_,sv,V=np.linalg.svd(A,full_matrices=False);U=V[:8].T;assert sv[7]>sv[0]*1e-8
    for j in range(8):
        if U[np.argmax(abs(U[:,j])),j]<0:U[:,j]*=-1
    g=Bridge(m,c['owner_pin'],U,tuple(str(a) for a in ANCHORS),capacity=16)
    active={a:{} for a in ANCHORS};proofs={};admitted=0;bad=0
    for r in fit:
        if r['source'] not in train:continue
        s=r['source'];gain=r['gain'];k=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,k)
        pp,other=qualified(large,k);assert p==pp and canonical(pins)==canonical(other)
        raws=raw[s,gain];assert len(raws)==2 and all(canonical(v['pins'])==canonical(pins) for v in raws)
        phys=digest(canonical(dict(owner=c['owner_pin'],encoder=c['encoder']['sha256'],source=s,gain=gain,capture=[dict(sign=v['sign'],vectors=v['vectors']['sha256'],raw=v['raw']['sha256'],winners=v['winners']) for v in sorted(raws,key=lambda x:x['sign'])])))
        g.admit(str(gain),k,0,p,pins,phys,r['z1'][None],r['z2'][None],expected_root=g.roots()[str(gain)])
        active[gain][s]=r;proofs[gain,s]=(k,p,pins,phys);admitted+=1
    cues=np.stack([r['z1'] for r in rows if r['split'] in ('val','held')])
    prior={str(a):g.compile(str(a),.1) for a in ANCHORS};before={k:g.predict(cues,p) for k,p in prior.items()};roots=g.roots()
    # Revoke an actual witness of a source outside every registered transition role.
    outside=next(s for s in w.states if s not in train);body.revoke(w.receipts[outside][0])
    for p in prior.values():bad+=reject(lambda p=p:g.predict(cues,p))
    m=m.refresh();ref=g.refresh(m);assert ref['revoked']==0 and ref['preserved']==24 and roots==g.roots()
    after={str(a):g.compile(str(a),.1) for a in ANCHORS};protected=0
    for k,p in after.items():
        np.testing.assert_array_equal(g.predict(cues,p),before[k]);protected+=before[k].size
        bad+=reject(lambda k=k:g.predict(cues,prior[k]))
    # Now drop one independent witness of a real registered source address.
    s=names[4];body.revoke(w.receipts[s][0]);m=m.refresh();ref=g.refresh(m)
    assert ref['revoked']==3 and ref['preserved']==21 and all(g.roots()[k]!=roots[k] for k in roots)
    n=0;delta=0.
    for a in ANCHORS:
        old=active[a].pop(s);k,p,pins,phys=proofs[a,s]
        bad+=reject(lambda:g.admit(str(a),k,1,p,pins,phys,old['z1'][None],old['z2'][None],expected_root=g.roots()[str(a)]))
        bad+=reject(lambda:g.predict(cues,after[str(a)]))
        q=g.compile(str(a),.1);z=g.predict(cues,q)
        rr=list(active[a].values());x=np.stack([r['z1'] for r in rr])@U;y=np.stack([r['z2'] for r in rr])@U
        B,b=direct(x,y);t=cues@U;expected=cues+((t@B+b)-t)@U.T;np.testing.assert_allclose(z,expected,atol=2e-10,rtol=1e-8)
        delta=max(delta,float(np.max(abs(z-expected))));n+=z.size
    # A revision with the SAME semantic value but different independent evidence pins
    # must also invalidate old physical observation authority. No invented fresh trajectory.
    source=names[5];body.write(report('obs-'+source,'red',source,w.states[source],revision=1),expected_prior=0)
    m=m.refresh();ref=g.refresh(m);assert ref['revoked']==3 and ref['preserved']==18
    for a in ANCHORS:
        old=active[a].pop(source);k,p,pins,phys=proofs[a,source]
        newp,newpins=qualified(m,k);assert newp!=p and canonical(newpins)!=canonical(pins)
        bad+=reject(lambda:g.admit(str(a),k,1,p,pins,phys,old['z1'][None],old['z2'][None],expected_root=g.roots()[str(a)]))
        q=g.compile(str(a),.1);z=g.predict(cues,q);rr=list(active[a].values())
        x=np.stack([r['z1'] for r in rr])@U;y=np.stack([r['z2'] for r in rr])@U
        B,b=direct(x,y);t=cues@U;expected=cues+((t@B+b)-t)@U.T;np.testing.assert_allclose(z,expected,atol=2e-10,rtol=1e-8)
        delta=max(delta,float(np.max(abs(z-expected))));n+=z.size
    return dict(seed=seed,admitted=admitted,unrelated_preserved=24,changed_witness_revoked=3,same_value_revision_revoked=3,other_sources_preserved=18,stale_rejections=bad,
                unrelated_prediction_bitwise=protected,changed_prediction_coordinates=n,max_direct_delta=delta)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(v) for v in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
