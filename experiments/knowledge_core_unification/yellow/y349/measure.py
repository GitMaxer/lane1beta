"""Actual context calibration lifecycle: source-qualified retained chart counterfactual."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from experiments.knowledge_core_unification.hkb.bound_world import report,HOME
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack
from ..y332.geometry import old_span
from ..y338.gateway import CurrentM
from ..y340.relation import world,key,BPLACE,centered,fit,transform
from ..y343.normalize import normalize
from ..y344.project import project
from .gateway import Chart
from ..y340.audit import independent_fit
from ..y348.audit import project_independent
from ..y334.secant import step
def observed(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,states=world(seed);mem=HKB.acquire(body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256'];ac=c['arms']['factor'];base=CurrentM(mem,m['owner']+':factor');paired=m['groups']['paired'];held=m['groups']['held']
    A={};B={};pinsA={};pinsB={}
    def feature(r):
        if r['first'] is None:return None,None
        z=r['rows'][r['first']];return centered(unpack(z['lanes']['basal']),seed,'factor',r['context']),z
    for r in ac['trainA']:
        x,z=feature(r)
        if x is None:continue
        s=r['source'];k=key(s,'A');p,pins=qualified(mem,k);assert p==r['proof'] and canonical(pins)==canonical(r['pins'])
        pin=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        base.admit(k,p,pins,z['tick'],pin,x,expected_root=base.root)
        if s in paired:A.setdefault(s,[]).append(x);pinsA.setdefault(s,[]).append(pin)
    np.testing.assert_array_equal(base.state,unpack(ac['operator']))
    for r in ac['trainB']:
        x,z=feature(r)
        if x is None:continue
        s=r['source'];k=key(s,'B');p,pins=qualified(mem,k);assert p==r['proof'] and canonical(pins)==canonical(r['pins'])
        pin=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
        B.setdefault(s,[]).append(x);pinsB.setdefault(s,[]).append(pin)
    g=Chart(mem,base)
    for s in paired:
        ka,kb=key(s,'A'),key(s,'B');ap,apins=qualified(mem,ka);bp,bpins=qualified(mem,kb)
        g.admit(ka,kb,ap,bp,apins,bpins,digest(canonical([pinsA[s],pinsB[s]])),A[s],B[s],expected_root=g.root)
    assert g._T==ac['transform'];plan=g.issue();reads=[]
    for r in ac['read']:
        if r['context']!='B' or r['source'] not in held:continue
        x,z=feature(r)
        if x is not None:
            k=key(r['source'],'B');p,pins=qualified(mem,k);assert p==r['proof'] and canonical(pins)==canonical(r['pins'])
            physical=digest(canonical([base._native,k,z['tick'],z['raw']['sha256'],z['sources']['sha256'],z['lanes']['basal']['sha256']]))
            reads.append((r['source'],x,p,pins,physical))
    prior=base.state;actions=[];refusals=0;coords=0
    def read(row,plan):
        s,x,p,pins,physical=row;return g.predict(key(s,'A'),key(s,'B'),x,plan,capture_proof=p,capture_pins=pins,physical_pin=physical)
    def denied(f):
        try:f()
        except (ValueError,AssertionError):return 1
        raise AssertionError('stale or absent accepted')
    def check_chart():
        nonlocal coords
        pairs=g._pairs
        if pairs:
            D=np.stack([p.x.mean(axis=0) for p in pairs]).mean(axis=0)-np.stack([p.z.mean(axis=0) for p in pairs]).mean(axis=0);T=independent_fit([p.ya for p in pairs],[p.yb for p in pairs])
        else:D=T=None
        assert T==g._T
        if D is not None:np.testing.assert_array_equal(D,g._delta)
        if T is None:
            return denied(g.issue),0
        p=g.issue();M=base.state;Q=old_span([v.x for v in base._events],256);n=0
        for row in reads:
            s,x,*_=row;r=x+D;r/=np.linalg.norm(r);q,rho=normalize(r,M,Q)
            if q is None:n+=denied(lambda:read(row,p));continue
            expected=project_independent(transform(q,T));v=read(row,p);np.testing.assert_allclose(v,expected,rtol=0.,atol=1e-13);coords+=len(v)
        return n,len(reads)-n
    _,count=check_chart();assert count==16;plan=g.issue()
    native_coords=0
    if m['protocol']=='Y348-v1':
        observed=[r for r in ac['read'] if r['context']=='B' and r['source'] in held and r['first'] is not None]
        assert len(observed)==len(reads)
        for row,r in zip(reads,observed,strict=True):
            assert row[0]==r['source'];np.testing.assert_allclose(read(row,plan),r['predictions']['native'],rtol=0.,atol=1e-12);native_coords+=32
    for kind,s in (('unrelated_revision',anchors[0]),('withdraw_B',paired[-1]),('same_value_B_revision',paired[-2]),('withdraw_A',paired[0])):
        ctx='A' if kind in ('unrelated_revision','withdraw_A') else 'B';place=HOME if ctx=='A' else BPLACE
        if kind in ('unrelated_revision','same_value_B_revision'):
            body.write(report('obs-'+ctx+'-'+s,'red',s,states[s,ctx],revision=1,place=place),expected_prior=0)
        else:
            p,pins=qualified(mem,key(s,ctx));body.revoke(pins[0])
        refusals+=denied(lambda:read(reads[0],plan))
        mem=mem.refresh();r=g.refresh(mem)
        if ctx=='B' or kind=='unrelated_revision':np.testing.assert_array_equal(base.state,prior)
        else:
            rebuilt=np.zeros((256,32));history=[]
            for e in base._events:rebuilt,_=step(rebuilt,e.x,e.y,old_span(history,256),2);history.append(e.x)
            np.testing.assert_array_equal(base.state,rebuilt);prior=base.state
        refusals+=denied(lambda:read(reads[0],plan))
        n,count=check_chart();refusals+=n;actions.append(dict(kind=kind,retained_pairs=r['retained_pairs'],revoked_pairs=r['revoked_pairs'],identified=r['identified'],read_count=count,base_replayed=r['base']['replayed']))
        if r['identified']:plan=g.issue()
    # Held B source changes: old actual receipt refuses even under a newly issued chart plan.
    s=held[0];body.write(report('obs-B-'+s,'red',s,states[s,'B'],revision=1,place=BPLACE),expected_prior=0);mem=mem.refresh();r=g.refresh(mem);assert r['revoked_pairs']==0 and r['identified'];plan=g.issue();refusals+=denied(lambda:read(reads[0],plan))
    # Remove all remaining B calibration witnesses, forcing unidentified T.
    for p in list(g._pairs):
        pr,ps=qualified(mem,p.b);body.revoke(ps[0])
        mem=mem.refresh()
    r=g.refresh(mem);assert r['retained_pairs']==0 and not r['identified'];refusals+=denied(g.issue)
    return dict(seed=seed,calibration_pairs=8,new_physical_ticks=0,retained_read_coords=coords,native_prediction_coords=native_coords,refusals=refusals,actions=actions,final_pairs=r['retained_pairs'],ambiguous_refused=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[observed(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
