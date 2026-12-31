"""Actual observed fourth-event geometry; source-owned chart acquisition and withdrawal."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y286.measure import reject
from ..y268.audit import decode
from ..y276.bank import canonical,digest
from ..y280.receipts import paired
from .chart import Chart,directions

def run(d):
    rows,checks=paired(d);c=d['capture'];seed=c['seed'];assert not checks['refused']
    w=world(seed+20000,36);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert c['memory256']==m.generation and c['memory512']==large.generation
    W=decode(c['encoder']).astype(float);pairs={}
    for r in c['rows']:pairs.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    for v in rows:
        a,b=pairs[v['split'],v['source'],v['gain']][-1],pairs[v['split'],v['source'],v['gain']][1]
        idx=np.array(v['event_ticks'])-1
        v['raw']=(decode(b['raw'])[idx].astype(float)-decode(a['raw'])[idx].astype(float))/2
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));base_names=names[:4];new_names=names[4:]
    def rows_for(s):return sorted([r for r in fit if r['source']==s],key=lambda r:r['gain'])
    def observed(s,part):
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key)
        assert (p,pins)==qualified(large,key);raws=[];receipt=[]
        for r in rows_for(s):
            a=pairs['fit',s,r['gain']];assert all(canonical(v['pins'])==canonical(pins) for v in a.values())
            raws.append(r['raw'][:3] if part=='early' else r['raw'][3:])
            receipt.append([r['gain'],[(k,v['raw']['sha256'],v['vectors']['sha256'],v['winners']) for k,v in sorted(a.items())]])
        physical=digest(canonical([c['owner_pin'],c['encoder']['sha256'],s,part,receipt]))
        return key,p,pins,physical,np.vstack(raws)
    early=[observed(s,'early') for s in base_names];innov=[observed(s,'fourth') for s in new_names]
    chart=Chart(m,c['owner_pin'],'observed-target-event4',early,rank=2,innovation_rank=2);U=chart.base.copy();pin=chart.base_pin
    for k,p,pins,physical,x in innov:chart.admit(k,0,p,pins,physical,x,expected_root=chart.root)
    plan=chart.compile(expected_root=chart.root)
    query=np.stack([r['raw'] for r in rows if r['split']=='held']);before=query@U
    np.testing.assert_array_equal(chart.encode(query,plan)[0],before)
    def proj(x,u):return (x@u)@u.T
    results={}
    # Strong same-budget joint rank4 re-fit sees exactly same observations; it may rotate old coordinates.
    total=np.vstack([v[-1] for v in early+innov])
    _,_,V=np.linalg.svd(total,full_matrices=False);joint=V[:4].T
    random_u=directions(np.random.default_rng(seed+18).normal(size=(2,128)),2,U)
    prior_early=np.vstack([v['raw'][:3] for v in fit if v['source'] in new_names])
    wrong=directions(prior_early.reshape(-1,128),2,U)
    for part in ('val','gaincal','held'):
        x=np.stack([r['raw'] for r in rows if r['split']==part]);base=proj(x,U)
        choices=dict(base=base,innovation=chart.reconstruct(x,plan),random=base+proj(x-base,random_u),wrong_phase=base+proj(x-base,wrong),joint=proj(x,joint))
        y=x@W;results[part]={}
        for mode,hat in choices.items():
            lost=np.sum((hat-x)**2,axis=(0,2));norm=np.sum(x*x,axis=(0,2))
            results[part][mode]=dict(raw_fraction=(lost/np.maximum(norm,1e-30)).tolist(),projected_mse=np.mean((hat@W-y)**2,axis=(0,2)).tolist())
    # Independent eigensolver on actual observed residual covariance.
    def independently(available,plan):
        x=np.vstack([v[-1] for v in available]);z=x-proj(x,U);z=z-proj(z,U)
        _,V=np.linalg.eigh(z.T@z);Q=V[:,-2:]
        expected=Q@Q.T;actual=plan.innovation@plan.innovation.T
        np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=2e-8)
        return float(np.max(abs(expected-actual)))
    e1=independently(innov,plan);base_reconstruction=chart.reconstruct(query,plan);root=chart.root
    outside=next(s for s in w.states if s not in names);body.revoke(w.receipts[outside][0]);m=m.refresh();r=chart.refresh(m)
    assert r==dict(base_valid=True,revoked=0) and chart.root==root
    refused=reject(lambda:chart.encode(query,plan));plan2=chart.compile(expected_root=chart.root)
    np.testing.assert_array_equal(chart.reconstruct(query,plan2),base_reconstruction)
    # Withdraw one genuine independent non-base source; retained base coefficients exactly unchanged.
    removed=innov[0];body.revoke(w.receipts[removed[0][5]][0]);m=m.refresh();r=chart.refresh(m)
    assert r==dict(base_valid=True,revoked=1) and chart.root!=root and chart.base_pin==pin
    refused+=reject(lambda:chart.encode(query,plan2));plan3=chart.compile(expected_root=chart.root)
    np.testing.assert_array_equal(chart.encode(query,plan3)[0],before);e2=independently(innov[1:],plan3)
    k,p,pins,physical,x=removed;refused+=reject(lambda:chart.admit(k,1,p,pins,physical,x,expected_root=chart.root))
    # A base source loss must invalidate all plans, not conceal the dependency.
    body.revoke(w.receipts[base_names[0]][0]);m=m.refresh();r=chart.refresh(m);assert not r['base_valid']
    refused+=reject(lambda:chart.encode(query,plan3));refused+=reject(lambda:chart.compile(expected_root=chart.root))
    return dict(seed=seed,checks=checks,base_sources=4,innovation_sources=8,base_records=36,innovation_records=24,results=results,unrelated_bitwise=base_reconstruction.size,retained_base_coordinates=before.size,stale_rejections=refused,max_independent_projector_delta=max(e1,e2))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],{p:{m:v['raw_fraction'] for m,v in r['results'][p].items()} for p in ('gaincal','held')},r['max_independent_projector_delta'])
if __name__=='__main__':main()
