"""Fresh actor-held exact rank path with three source-only trust zones."""
import argparse,json,hashlib,inspect,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .benchmark_local_contrastive_revision import (root_module,SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,ROOT_SHA,timing)
from .local_contrastive_revision import make_inventory,global_score,winners,ranks
from .predictive_geometry_uncertainty import group_weights
from .source_zone_rank_trust import fit_gate,assign,fit_caps,apply_caps
SEEDS=(430101,430103,430107,430109,430113,430127)
TRUST_SHA='74100caa2fce41347584bbd654dc73b2475692a7f8a6dce736c9f7b58ccebea4'
G118_SHA='f16b2f7d019f14407389825c662e66a1cc8c22b96388fc87811a9a62c47813f9'
def roots():
    from ..goa_orange_integration import rank_trust_path as trust
    from ..goa_orange_integration import benchmark_rank_trust_wisdm as g118
    for m,h in ((trust,TRUST_SHA),(g118,G118_SHA)):
        if hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()!=h:raise ValueError("pinned root trust/revision code changed")
    return root_module(),trust,g118
def continued(root,X,Y,g,reg,source,target,initial=None):
    if initial is None:
        b=root.fit_contrastive(X,Y,g,mode='cross_full',source_view=source,target_view=target,reg=reg,maxiter=256)
        initial=np.asarray(b.coefficients)
    F,mask,t,w=root.dataset(X,Y,g,'cross_full');center,bounds=root.reference(X.shape[1],'cross_full')
    q=minimize(root.objective,initial,args=(F,mask,t,w,center,reg),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':1024,'ftol':1e-10,'gtol':1e-7})
    return root.ContrastiveOrientation('cross_full',source,target,X.shape[1],tuple(map(float,q.x)),reg,int(q.nit),bool(q.success))
def score_delta(inv,t,mode):
    d=np.asarray(t,float);D=inv.x.shape[1]
    if mode=='compact':return (-2*np.einsum('nd,nkd->nk',inv.x*d[:D],inv.y)+inv.y**2@d[D:])/D
    return (inv.y@d[:D]+inv.y**2@d[D:])/D
def stats(inv,s,rev,omit):
    rank=ranks(inv,s)
    def part(m):
        r=rank[m];g=inv.actor[m]
        return dict(n=len(r),actors=len(np.unique(g)),actor_mrr=float(group_weights(g)@(1/r))if len(r)else None,top1=int(np.sum(r==1)),per_actor={str(int(a)):float(np.mean(1/r[g==a]))for a in np.unique(g)})
    new=np.isin(inv.act,rev);om=np.isin(inv.act,omit);out=part(np.ones(len(rank),bool));out['new']=part(new);out['old']=part(~new&~om);out['omitted']=part(om)
    return out
def measures(inv,base,s,zone,rev,omit):
    a=stats(inv,s,rev,omit)
    old=~np.isin(inv.act,list(rev)+list(omit));new=np.isin(inv.act,list(rev));out=zone<0
    changes=winners(inv,s)!=winners(inv,base);w=group_weights(inv.actor[old])
    # Byte preservation across all supplied padded positions and actual candidate values.
    if s[out].tobytes()!=base[out].tobytes():raise AssertionError("outside zone changed")
    return dict(stats=a,old_winner_changes=int(np.sum(changes&old)),old_winner_change=float(w@changes[old]),new_winner_changes=int(np.sum(changes&new)),
        outside_queries=int(out.sum()),outside_scores=int(inv.mask[out].sum()),outside_old_queries=int(np.sum(out&old)),outside_old_scores=int(inv.mask[out&old].sum()),
        active_queries=int(np.sum(~out)),active_scores=int(inv.mask[~out].sum()),comparisons=inv.comparisons)
def panel(g,acts,ds,seed,source,root,trust,g118):
    rng=np.random.default_rng(seed);people=rng.permutation(np.unique(g));contexts=rng.permutation(np.unique(acts))
    old=list(contexts[:12]);rev=list(contexts[12:15]);omit=list(contexts[15:]);isold=np.isin(acts,old);isnew=np.isin(acts,rev);eligible=isold|isnew
    bm=np.isin(g,people[:20])&isold;cm=np.isin(g,people[20:28])&eligible;vm=np.isin(g,people[28:36])&eligible;hm=np.isin(g,people[36:]);om=vm&isold
    target='watch'if source=='phone'else'phone';w=group_weights(g[bm]);x=ds[source+'_invariant'];y=ds[target+'_invariant']
    xm=w@x[bm];ym=w@y[bm];xs=np.maximum(np.sqrt(w@((x[bm]-xm)**2)),1e-8);ys=np.maximum(np.sqrt(w@((y[bm]-ym)**2)),1e-8)
    X=(x-xm)/xs;Y=(y-ym)/ys
    calold=make_inventory(X,Y,g,acts,np.flatnonzero(om),om,seed+10)
    cal=make_inventory(X,Y,g,acts,np.flatnonzero(vm),vm,seed+11);held=make_inventory(X,Y,g,acts,np.flatnonzero(hm),hm,seed+12)
    opts=[]
    for reg in (.001,.01,.1,1.):
        b=continued(root,X[bm],Y[bm],g[bm],reg,source,target);s=global_score(calold,b.coefficients)
        z=stats(calold,s,rev,omit)
        opts.append((z['actor_mrr'],reg,b))
    _,reg,base=max(opts,key=lambda z:(z[0],z[1]));B=np.asarray(base.coefficients)
    m=bm|cm
    actual=continued(root,X[m],Y[m],g[m],reg,source,target,B)
    coef=np.asarray(actual.coefficients);d_full=coef-B
    known=np.stack([X[bm&(acts==v)].mean(axis=0)for v in old]);newcent=np.stack([X[cm&(acts==v)].mean(axis=0)for v in rev])
    th,gateopts=fit_gate(cal.x,known,newcent,cal.actor,np.isin(cal.act,rev))
    zv=assign(cal.x,known,newcent,th);zh=assign(held.x,known,newcent,th)
    sh=np.array(Y,copy=True);mismatch=0
    for a in people[20:28]:
        ii=np.flatnonzero(cm&isnew&(g==a))
        if len(ii)>1:sh[ii]=Y[np.roll(ii,1)];mismatch+=len(ii)
    evidence={'compact':(X[m],Y[m],g[m],'compact'),'bias':(X[m],Y[m],g[m],'bias'),'shuffled':(X[m],sh[m],g[m],'compact'),'old_only':(X[m&isold],Y[m&isold],g[m&isold],'compact')}
    models={};infos={}
    for name,(u,v,gg,mode)in evidence.items():
        ms,(fn,info)=timing(lambda:g118.fit_delta(base,u,v,gg,mode,reg),1);models[name]=(mode,np.asarray(info['coefficients']));infos[name]=dict(info,fit_ms=ms)
    infos['full']=dict(bytes=coef.nbytes,converged=actual.converged,steps=actual.steps)
    sv=global_score(cal,B);shold=global_score(held,B)
    cvold=np.isin(cal.act,old);cvnew=np.isin(cal.act,rev)
    scores={};result={}
    for name in ('compact','bias','shuffled','old_only','full'):
        if name=='full':
            dv=global_score(cal,coef)-sv;dh=global_score(held,coef)-shold
        else:
            mode,t=models[name];dv=score_delta(cal,t,mode);dh=score_delta(held,t,mode)
        scores[name]=(dv,dh)
        paths=[('zone',zv,zh,3),('gate',np.where(zv>=0,0,-1),np.where(zh>=0,0,-1),1),('global',np.zeros(len(zv),int),np.zeros(len(zh),int),1)]
        for label,vc,hc,k in paths:
            start=time.perf_counter();a,proof=fit_caps(cal,sv,dv,vc,cvold,cvnew,trust,k);calms=(time.perf_counter()-start)*1e3
            cv=apply_caps(sv,dv,vc,a);hv=apply_caps(shold,dh,hc,a)
            if np.any(winners(cal,cv)[cvold]!=winners(cal,sv)[cvold]):raise AssertionError("CAL exact old rank changed")
            key=name+'_'+label
            result[key]=dict(alpha=a.tolist(),proof=proof,cal_ms=calms,bytes=infos[name]['bytes']+8*k+(known.nbytes+newcent.nbytes+8 if label!='global'else 0),
                cal=measures(cal,sv,cv,vc,rev,omit),held=measures(held,shold,hv,hc,rev,omit))
        for label,vc,hc,k in [('unrestricted_gate',np.where(zv>=0,0,-1),np.where(zh>=0,0,-1),1),('unrestricted_global',np.zeros(len(zv),int),np.zeros(len(zh),int),1)]:
            if name not in ('compact','full'):continue
            av=np.ones(k);cv=apply_caps(sv,dv,vc,av);hv=apply_caps(shold,dh,hc,av)
            result[name+'_'+label]=dict(alpha=av.tolist(),cal=measures(cal,sv,cv,vc,rev,omit),held=measures(held,shold,hv,hc,rev,omit))
    basecal=measures(cal,sv,sv,np.full(len(sv),-1),rev,omit);baseheld=measures(held,shold,shold,np.full(len(shold),-1),rev,omit)
    controls=('compact_gate','compact_global','bias_zone','shuffled_zone','old_only_zone','bias_gate','shuffled_gate','old_only_gate')
    ctrl=max(controls,key=lambda k:result[k]['cal']['stats']['new']['actor_mrr']);p=result['compact_zone'];c=result[ctrl]
    def gate(sp):
        a=p[sp]['stats']['new'];b=c[sp]['stats']['new'];gain=a['actor_mrr']-b['actor_mrr'];wins=sum(a['per_actor'][k]>b['per_actor'][k] for k in b['per_actor'])
        return dict(gain=gain,wins=wins,groups=b['actors'],pass_gate=bool(gain>=.02 and wins>b['actors']/2))
    gcal=gate('cal');gheld=gate('held');oldloss=p['held']['stats']['old']['actor_mrr']-baseheld['stats']['old']['actor_mrr']
    return dict(seed=seed,source=source,actors=people.tolist(),old=old,revised=rev,omitted=omit,reg=reg,base_converged=base.converged,threshold=th,gate_options=gateopts,
       old_centroids=known.tolist(),new_centroids=newcent.tolist(),credit_new=int(np.sum(cm&isnew)),shuffled=mismatch,fit_infos=infos,cal_digest=cal.digest,held_digest=held.digest,
       cal_gate_counts=[int(np.sum(zv==z))for z in (-1,0,1,2)],held_gate_counts=[int(np.sum(zh==z))for z in (-1,0,1,2)],
       base_cal=basecal,base_held=baseheld,arms=result,strongest=ctrl,gates=dict(cal=gcal,held=gheld,old_mrr_change=oldloss,joint=bool(gcal['pass_gate']and gheld['pass_gate']and oldloss>=-.01 and p['held']['old_winner_change']<=.05)))
def run(path,out):
    root,trust,g118=roots();g,a,ds=load(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed in SEEDS:
        for view in ('phone','watch'):
            if any(r['seed']==seed and r['source']==view for r in rows):continue
            r=panel(g,a,ds,seed,view,root,trust,g118);rows.append(r)
            out.write_text(json.dumps(dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,root_sha=ROOT_SHA,trust_sha=TRUST_SHA,g118_sha=G118_SHA,panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,view,r['arms']['compact_zone']['alpha'],r['gates'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--descriptors',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.descriptors,a.out)
