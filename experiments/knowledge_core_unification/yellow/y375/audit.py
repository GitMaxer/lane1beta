"""Independent actual native token route, source proof and physical receipt audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,report
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y295.native import unpack,pack
from ..y313.audit import independent_address,mix
from ..y329.native import TRAIN,HELD
from ..y250.readout import metrics,target
from ..y360.monotone import update
from ..y374.resolver import Resolver
from .native import SEEDS,NOVEL
def check(doc):
    seed=doc['seed'];assert seed in SEEDS and doc['matched_ticks']==384 and doc['physical_ticks']==384+doc['extra_control_ticks'] and doc['rollback_exact']
    a,b=doc['arms']['reference'],doc['arms']['routed'];assert a['owner_after']==b['owner_after']
    w=world(seed+20000,8);mem=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    names=sorted(w.states);keys={s:(*HOME,'sense','agent',s,'patient') for s in names};labels={}
    for s,k in keys.items():
        p,q=qualified(mem,k);v=doc['truth'][s];assert (p,q)==qualified(large,k) and tuple(v['key'])==k and v['proof']==p and canonical(q)==canonical(v['pins'])
        labels[s]=target(factual(w.body,_probe(k)).paired);np.testing.assert_array_equal(labels[s],v['target'])
    obs={};ticks=0;coords=0;missing=0
    def validate(r,s,t,clock,acquire,mem):
        nonlocal ticks,missing
        k=keys[s];p,q=qualified(mem,k)
        assert r['source']==s and r['text']==t and r['acquire']==acquire and tuple(r['key'])==k and r['proof']==p and canonical(r['pins'])==canonical(q)
        x=unpack(r['input']).astype(float);cue=unpack(r['cue_input']).astype(float)
        np.testing.assert_allclose(x,mix(cue,independent_address(k,None)),atol=2e-6,rtol=0.)
        obskey=(s,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if obskey in obs:assert obs[obskey]==v
        else:obs[obskey]=v
        first=None;feature=None;assert len(r['rows'])==4
        for j,f in enumerate(r['rows']):
            assert f['tick']==clock+j+1
            raw=unpack(f['raw']);src=unpack(f['sources'])
            assert raw.shape==src.shape==(1,128) and np.array_equal(src==-1,raw==0) and np.isin(src,(-2,-1,0,1)).all()
            assert set(map(int,f['basal']))==set(f['active'])
            z=np.zeros((2,128))
            for k0,v0 in f['basal'].items():
                a0=unpack(v0);assert a0.shape==(1,128) and np.isfinite(a0).all() and (a0>=0).all();z[int(k0)]=a0
            assert set(map(int,np.unique(src[src>=0])))<=set(f['active'])
            z-=z.mean(axis=1,keepdims=True);y=z.ravel();n=float(np.linalg.norm(y))
            if first is None and np.any(src>=0) and n>1e-12:first=j;feature=y/n
        assert first==r['first'];ticks+=4
        if first is None:
            missing+=1;assert r['physical'] is None and r['feature'] is None;return None
        physical=digest(canonical([doc['native_owner'],r['epoch'],k,p,q,r['ids'],r['input'],r['rows'][first]]))
        assert physical==r['physical'];np.testing.assert_array_equal(feature,unpack(r['feature']));return feature
    read_scores={};route_count=0;events=[]
    for arm,ac in doc['arms'].items():
        clock=doc['start'];M=np.zeros((256,32));xs=[];ys=[];ss=[];training={k:[] for k in keys.values()}
        expected=[(s,t.format(s)) for s in names for t in TRAIN];assert len(ac['training'])==len(expected)
        for r,(s,t) in zip(ac['training'],expected,strict=True):
            x=validate(r,s,t,clock,True,mem);clock+=4;training[keys[s]].append(r['ids'])
            if x is None:continue
            y=labels[s];M,_=update(M,x,y,xs,ys);xs.append(x);ys.append(y);ss.append(s);assert r['operator']==pack(M,'<f8')['sha256'];coords+=M.size
        np.testing.assert_array_equal(M,unpack(ac['M']));resolver=Resolver(mem,training);vals=[]
        expected=[(s,t.format(s)) for s in names for t in (*HELD,*NOVEL)];assert len(ac['read'])==len(expected)
        for r,(s,t) in zip(ac['read'],expected,strict=True):
            x=validate(r,s,t,clock,False,mem);clock+=4
            if arm=='routed':
                route=resolver.route(r['ids']);assert route is not None and route[0]==keys[s] and route[1]==r['proof'] and canonical(route[2])==canonical(r['pins']);route_count+=1
            if x is not None:
                pred=x@M;np.testing.assert_array_equal(pred,r['prediction']);vals.append((labels[s],pred))
        assert clock==doc['start']+192
        read_scores[arm]=metrics(np.stack([v[0] for v in vals]),np.stack([v[1] for v in vals]))
        if arm=='routed':events=list(zip(ss,xs,ys,strict=True))
    for section in ('training','read'):
        for r,z in zip(a[section],b[section],strict=True):
            assert all(r[k]==z[k] for k in ('source','text','key','ids','cue_input','input','rows','first','feature','prediction'))
    assert read_scores['reference']==read_scores['routed']
    kinds={};false_routes={};state_changes=0;cache_only=0;clock=doc['start']+192
    for v in doc['refusals']:
        route=resolver.route(v['ids']);assert (route is not None)==v['accepted']
        kinds[v['kind']]=kinds.get(v['kind'],0)+1
        before,after=v['before'],v['after'];assert before['root']==after['root']
        if route is not None:
            r=v['receipt'];s=route[0][5];assert r['source']==s and r['ids']==v['ids']
            validate(r,s,v['text'],clock,False,mem);clock+=4;assert after['tick']==before['tick']+4
            false_routes[v['kind']]=false_routes.get(v['kind'],0)+1
        else:
            assert v['receipt'] is None and before['tick']==after['tick']
            if before['full']!=after['full']:
                state_changes+=1;cache_only+=int(before['physics']==after['physics'] and before['bpe_cache']!=after['bpe_cache'])
    assert kinds=={'unknown':4,'ambiguous':8,'suffix':8,'unseen_boundary':8}
    rev=doc['revision'];s=rev['source'];assert rev['stale_refused'] and rev['delta']['base']['revoked_events']==2 and rev['delta']['removed']==1
    w.body.write(report('obs-'+s,'red',s,w.states[s],revision=1),expected_prior=0)
    try:resolver.route(rev['removed_ids'])
    except ValueError:pass
    else:raise AssertionError('stale geometry')
    mem=mem.refresh();assert resolver.refresh(mem)==1 and resolver.route(rev['removed_ids']) is None and resolver.route(rev['other_ids'])[0]==keys[rev['other']]
    R=np.zeros((256,32));xs=[];ys=[]
    for s0,x,y in events:
        if s0==s:continue
        R,_=update(R,x,y,xs,ys);xs.append(x);ys.append(y)
    np.testing.assert_array_equal(R,unpack(rev['retained']));coords+=R.size
    assert ticks==doc['physical_ticks']
    return dict(seed=seed,physical_ticks=ticks,exact_coordinates=coords,physical_missing=missing,held_routes=route_count,refused=dict(**kinds,stale=1,revoked=1),read_scores=read_scores,false_routes=false_routes,state_changes=state_changes,bpe_cache_only_changes=cache_only,qualified=route_count==32 and missing==0 and not false_routes and state_changes==0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[check(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
