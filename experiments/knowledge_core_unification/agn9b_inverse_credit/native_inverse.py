"""Nonlinear inverse credit on actual witnessed FIT contrasts, native evaluation."""
import argparse,json,tempfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np,torch
import receiver_adapter as ra
from receptor import orthogonal_chart,MAX_RESIDUAL
from exact_reach import envelope
from inverse_credit import inverse_threshold,fit
from pair_local import observed
from native_shared_state import coverage,WideSource,scaled_owner,_checkpoint,_native_sha,mesh_weights,panel,aggregate,FIT,CAL,HELD,NAMES,FP,CP,HP,CONFIRM,CONF_PHASE,Memory,acquire_residual_fit,match_global,arm_gate
from eligibility import permute_delta
from pack_cache import scoped_pack_cache

def vec(x):return x.detach().cpu().numpy().reshape(-1)
@contextmanager
def capture_fit():
    old=ra.ReceiverAdapter.events
    def events(self,row,diag):
        records=old(self,row,diag)
        for br in row['branches']:
            z=br['zone'];rec=records[z];pre=self.pre[z];col=self.owner.moe_cortex.columns[z];g=np.asarray(br['tree_before_tangent'],float).reshape(-1)
            t=torch.as_tensor(g.reshape(1,-1),dtype=torch.float32,device=col.pyr.noise.device);weights,_,_,_=ra.distribution(pre,t)
            branch=np.asarray(br['presented_raw_projection'],float)-np.asarray(br['base_raw_projection'],float)
            u,rho,d,Q=orthogonal_chart(g,ra.array(col.dendrite.alpha).astype(float),branch,ra.array(col.w_ff.w_slow).astype(float),np.asarray(br['delivered'],float),weights)
            a=rec['angle'];lo,hi=envelope(g,u,rho,d,Q,a,MAX_RESIDUAL)
            def det(y,pre=pre,t=t):return vec(ra.predict(pre.base,torch.as_tensor(y.reshape(t.shape),dtype=t.dtype,device=t.device))[0])
            actual=np.asarray(br['tree_conductance'],float).reshape(-1);m=rec['margin'];offset=m-det(actual)
            def pred(y,det=det,offset=offset):return det(y)+offset
            ml,mh=pred(lo),pred(hi);s=pre.base.state;c=pre.base.cfg;mods=pre.base.mods
            nonneg=all(float(x)>=0 for x in (c['g_l'],c['g_d'],mods.get('p_rel',1.),mods.get('scco_basal_gain',1.),mods.get('a1_gain',1.)))
            cert=(vec(s['v_d'])<=c['e_exc'])&(vec(s['v_s'])<=c['e_exc'])&(c['e_l']<=c['e_exc'])&nonneg
            if np.any((ml>mh+2e-4)&cert) or np.any(((m<ml-2e-4)|(m>mh+2e-4))&cert):raise RuntimeError('physical inverse envelope')
            rec.update(inv=dict(predict=pred,lo=lo,hi=hi,ml=ml,mh=mh,cert=cert,base=g.mean()+rho*np.cos(a)*u,direction=d,coef=float(rho*np.sin(a))))
        return records
    ra.ReceiverAdapter.events=events
    try:yield
    finally:ra.ReceiverAdapter.events=old

def examples(pairs,z,protect_context=True):
    out=[];stats=dict(role=0,context=0,conflict=0,missing=0,inverse_eligible=0,missing_eligible=0)
    if len(pairs)%2 or any(pairs[i]['phase']!=pairs[i+1]['phase'] for i in range(0,len(pairs),2)):raise ValueError('context provenance')
    for i in range(0,len(pairs),2):
        a,b=[p['zones'].get(z) for p in pairs[i:i+2]]
        if a is None or b is None:continue
        obs=[observed(*v) for v in (a,b)]
        ctx=[observed(a[k],b[k])[0] for k in (0,1)]
        for j,ends in enumerate((a,b)):
            t,spread,_=obs[j];peer,ps,_=obs[1-j];t=np.where(t*peer<0,0.,np.where(t==0,.5*peer,.5*t));spread=np.maximum(spread,ps)
            for k,rec in enumerate(ends):
                teach=t*(1 if k==0 else -1);ct=ctx[k]*(1 if j==0 else -1);inv=rec['inv'];m=np.asarray(rec['margin'],float);sp=np.asarray(rec['spikes'])!=0;op=np.asarray(rec['open'],bool);slope=np.asarray(rec['slope'],float);sd=np.asarray(rec['sd'],float);chem=float(rec['chemistry']);g=inv['coef']
                stats['role']+=int(np.count_nonzero(teach));stats['context']+=int(np.count_nonzero(ct));stats['conflict']+=int(np.count_nonzero(teach*ct<0))
                # Context signs are observed physical contrasts, not labels.
                # In guarded arm they override incompatible sister credit.
                sign=np.sign(teach);wt=abs(teach)
                if protect_context:
                    sign=np.where(ct!=0,np.sign(ct),sign);wt=np.where(ct!=0,1.,wt)
                missing=((sign>0)&~sp)|((sign<0)&sp);stats['missing']+=int(missing.sum())
                width=np.sqrt(sd**2+(.55*abs(slope)*g)**2+spread**2+.025**2)
                desired=np.where(missing,.25*width,np.minimum(.25*width,abs(m)))
                # If only a smaller crossing is locally possible, it is
                # reported separately; threshold itself is never changed.
                possible=np.where(sign>0,inv['mh'],-inv['ml'])
                desired=np.minimum(desired,np.maximum(possible,0.))
                valid=(sign!=0)&op&inv['cert']&(abs(slope)>1e-10)&(g>1e-12)&(chem>0)&(abs(m)<=3*width)&(possible>=0.)
                y,ok=inverse_threshold(inv['predict'],inv['lo'],inv['hi'],desired*sign,sign,valid)
                stats['inverse_eligible']+=int(ok.sum());stats['missing_eligible']+=int((missing&ok).sum())
                if np.any(ok):
                    # Conductance targets derive from nonlinear comparator
                    # inversion; weights reflect measured chemistry and slope.
                    w=np.sqrt(wt*chem*np.exp(-.5*(m/width)**2))*abs(slope)*ok
                    out.append(dict(feature=rec['feature'],basis=rec['basis'],direction=inv['direction'],base=inv['base'],coef=g,target=y,sign=sign,weight=w))
    return out,stats

def acquire(pairs,mem,guard):
    out=[];stats=[]
    for z,m in enumerate(mem):
        rows,info=examples(pairs,z,guard);ready=float(np.mean([x['chemistry'] for v in pairs for x in v['zones'].get(z,())])) if rows else 0.
        d,r=fit(rows,m.witness.basis,m.stable.n,ready);out.append(d);stats.append(dict(**info,**r,readiness=ready))
    return out,stats
def qualify(cal,confirm,held):
    gates={a:arm_gate(cal,a) for a in cal['rows'][0]['metrics'] if a!='base'}
    conf={a:arm_gate(confirm,a) for a in confirm['rows'][0]['metrics'] if a!='base'}
    h=aggregate(held);controls=('linear','inverse','sham')
    pick=bool(gates['guarded']['calibrated'] and gates['guarded']['gain']>max(gates[k]['gain'] for k in controls)+1e-12)
    confirmed=bool(pick and conf['guarded']['calibrated'] and conf['guarded']['gain']>max(conf[k]['gain'] for k in controls)+1e-12)
    qual=bool(confirmed and h['guarded']['score']>max(h[k]['score'] for k in ('base',*controls))+1e-12 and h['guarded']['distinct']>0)
    return dict(picked=pick,confirmed=confirmed,qualified=qual,cal_gates=gates,confirm_gates=conf,held=h)
def run(seed,root,columns,neurons,device,quick):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    if any(any(int((cl.dendrite.mask==i).sum())==0 for i in range(7)) for cl in q.moe_cortex.columns):q.close();raise ValueError('empty branch')
    q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];allp=[];res=[]
    fp=(1,2,7) if quick else FP;cp=(3,13) if quick else CP;cf=(9,19) if quick else CONF_PHASE;hp=(5,17) if quick else HP
    try:
        for i,name in enumerate(NAMES):
            with capture_fit():fitp,pairs,features=panel(q,src,seed,w,mw,'inverse-fit'+name,FIT[i],fp,dict(base=base),'base',collect=True)
            allp.append(fitp);linear,le=acquire_residual_fit(pairs,mem,'fit');inverse,ie=acquire(pairs,mem,False);guarded,ge=acquire(pairs,mem,True)
            names=('linear','inverse','guarded','sham');sham=[permute_delta(x,seed+100*i+z) for z,x in enumerate(guarded)];maps,norms,cap=match_global(linear,inverse,guarded,sham)
            specs=dict(base=base,**dict(zip(names,maps,strict=True)))
            cal,_,calf=panel(q,src,seed,w,mw,'inverse-cal'+name,[CAL[i]],cp,specs,'base',collect=True);allp.append(cal)
            con,_,conf=panel(q,src,seed,w,mw,'inverse-confirm'+name,CONFIRM[i],cf,specs,'base',collect=True);allp.append(con)
            held,_,heldf=panel(q,src,seed,w,mw,'inverse-held'+name,[HELD[i],(HELD[i][0],HELD[i][1],29,30)],hp,specs,'base',collect=True);allp.append(held)
            res.append(dict(stage=name,evidence=dict(linear=le,inverse=ie,guarded=ge),norms_before=norms,matched_norm=cap,norms_after=[float(np.sqrt(sum(x.norm**2 for x in m))) for m in maps],coverage=dict(fit=coverage(features,specs),cal=coverage(calf,specs),confirm=coverage(conf,specs),held=coverage(heldf,specs)),**qualify(cal,con,held)))
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
        checks=[c for p in allp for r in p['rows'] for c in r['checks']]
        return dict(version='AGN-inverse-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),quick=quick,actual_ticks=sum(p['ticks'] for p in allp),checks={k:sum(c[k] for c in checks) for k in checks[0]},realized_margin_slots=sum(p['predictor_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),stages=res,phase_panels=allp,rollback=True,admitted_updates=0)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,required=True);p.add_argument('--neurons',type=int,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:
  with scoped_pack_cache(8) as cache:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);r['pack_cache']=cache.stats()
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('stages','phase_panels')},flush=True)
