"""M302 one actual observation identifies a local transport operator.
Rather than copying its forecast residual additively, project future motion
onto the previously predicted direction, or estimate a scalar speed factor.
FIT field fixed, CAL chooses geometric locality and gain before HELD source
publication. All observed source evidence from real receipts. Query has a
physical state, no actor identity. No forecast is admitted as a fact.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .derived_experience_field import signed
from .grouped_derived_field import GroupedDerivedField
from .derived_field_refresh import refresh_fields
from ..global_merge.experience_core import ExperienceCore
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..hkb.body import _receipt

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq,reserve_held_identity=True);template=owner.snapshot();model=models[preds[0]];scope,context,predicate=model._scope;_,body=owner.views();records={}
    for r in by_pred[preds[0]]:
        a=body._active.get(r[0]);assert a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]);o=a[1]
        if o.partition!='validate':continue
        t,k=divmod(o.time,4);records.setdefault((o.group,t),{})[k]=(signed(o.before),signed(o.after))
    C=[];groups=[]
    for (g,t),v in sorted(records.items()):
        assert set(v)=={0,1,2};np.testing.assert_array_equal(v[0][1],v[1][0]);np.testing.assert_array_equal(v[1][1],v[2][0]);C.append(np.stack((v[0][0],v[0][1],v[1][1],v[2][1])));groups.append(g)
    C=np.stack(C);groups=np.asarray(groups);_,ix,n=np.unique(groups,return_inverse=True,return_counts=True);weights=1/n[ix];g=owner.digest()
    def move(c,m,x):return m.predict(c,x,expected_generation=c.digest())
    old_velocity=move(owner,model,C[:,0])-C[:,0];residual=C[:,1]-C[:,0]-old_velocity;rms=np.sqrt(np.mean((C[:,1]-C[:,2])**2,axis=1));scale=max(.05,float(np.median(rms)));other=np.asarray([next(j for j in range(len(C)) if groups[j]!=groups[i]) for i in range(len(C))]);otherC=C[other]
    def forecast(c,m,x,anchor,e,d0,mode,gain,width,h=2):
        out=[];cur=np.array(x,copy=True);denom=np.sum(d0*d0,axis=-1)+.05
        for _ in range(h):
            base=move(c,m,cur);delta=base-cur;dist=np.mean((cur-anchor)**2,axis=-1);gate=np.exp(-dist/(2*width**2)) if np.isfinite(width) else np.ones_like(dist)
            if mode=='rank_one':factor=np.clip(np.sum(delta*d0,axis=-1)/denom,-1.5,1.5);correction=e*factor[...,None]
            elif mode=='scalar':factor=np.clip(np.sum(e*d0,axis=-1)/denom,-.75,1.5);correction=delta*factor[...,None]
            else:correction=e
            cur=np.clip(base+gain*gate[...,None]*correction,-1,1);out.append(cur)
        return np.stack(out,axis=-2)
    def mse(p,t,w):return float(np.average(np.mean((p-t)**2,axis=(1,2)),weights=w))
    opts=[]
    for mode in ('additive','rank_one','scalar'):
        for gain in (0.,.125,.25,.5,1.):
            for width in (.5*scale,scale,2*scale,np.inf):
                own=forecast(owner,model,C[:,1],C[:,1],residual,old_velocity,mode,gain,width);unrel=forecast(owner,model,otherC[:,1],C[:,1],residual,old_velocity,mode,gain,width);loss=mse(own,C[:,2:],weights);collateral=mse(unrel,otherC[:,2:],weights);opts.append((loss,collateral,mode,gain,width))
    base=next(a for a in opts if a[3]==0);eligible=[v for v in opts if v[1]<=base[1]*1.01];best={mode:min((v for v in eligible if v[2]==mode),key=lambda v:(v[0],v[1],v[3],v[4])) for mode in ('additive','rank_one','scalar')};rng=np.random.default_rng(seed+302000);ids=[];seen=set()
    for i in rng.permutation(len(he)):
        group=seq[he[i]]['group']
        if group not in seen:seen.add(group);ids.append(i)
    def enc(v):
        f={};level={}
        for j,z1 in enumerate(v):
            a=float(z1);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];level[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,level
    cases=[]
    for j,i in enumerate(ids):
        c=ExperienceCore.restore(template);old=GroupedDerivedField(c,tuple(by_pred[predicate]),expected_generation=c.digest(),scope=scope,context=context,predicate=predicate);s=seq[he[i]];v=s['values'];u=seq[he[ids[(j+1)%len(ids)]]]['values'];key='motion-'+sha256((s['pin']+':0:1').encode()).hexdigest();a,al=enc(v[0]);b,bl=enc(v[1]);packet=event(key,str(s['group']),key,predicate,'sensor',partition='fit',scope=scope,context=context,time=int(he[i])*4,before=a,after=b,before_levels=al,after_levels=bl);receipt=c.revise((packet,),expected_digest=c.digest())[0].receipt
        (fresh,)=refresh_fields(c,(old,),expected_generation=c.digest());assert fresh is not None and fresh.model_pin==old.model_pin;_,cb=c.views();active=cb._active.get(receipt[0]);assert active is not None and _receipt(active[0])==receipt and cb._atlas.current(cb._owner,active[0]);o=active[1];prior=signed(o.before);anchor=signed(o.after);np.testing.assert_allclose(anchor,v[1],atol=1e-14);d0=move(c,fresh,prior)-prior;e=anchor-prior-d0;before=c.snapshot();arms={}
        p0=forecast(c,fresh,anchor,anchor,e,d0,'additive',0.,np.inf);t0=forecast(c,fresh,u[1],anchor,e,d0,'additive',0.,np.inf);arms['base']=dict(own=float(np.mean((p0-v[2:])**2)),unrelated=float(np.mean((t0-u[2:])**2)),field_delta=0.)
        for name,option in best.items():
            mode,gain,width=option[2:];p=forecast(c,fresh,anchor,anchor,e,d0,mode,gain,width);t=forecast(c,fresh,u[1],anchor,e,d0,mode,gain,width);arms[name]=dict(own=float(np.mean((p-v[2:])**2)),unrelated=float(np.mean((t-u[2:])**2)),field_delta=float(np.linalg.norm(t-t0)))
        assert c.snapshot() is before;cases.append(dict(arms=arms,actual_receipt=True))
    assert owner.snapshot() is template;return dict(seed=seed,held_actor_cases=len(ids),cal_sequences=len(C),source_receipts=len(receipts),cal_baseline=list(base[:4]),cal_options={k:list(v[:4])+[None if np.isinf(v[4]) else v[4]] for k,v in best.items()},cases=cases)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (302101,302111,302121):
        x=run(seed,seq);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(scope='local physical transport rank-one and scalar velocity adaptation, actual registered HKB observation, actor-independent CAL and unrelated control',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
