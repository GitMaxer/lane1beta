"""GEO38 observed cross-view directed retrieval, local score revision."""
from __future__ import annotations
import argparse,json,time,hashlib,inspect
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load
from .predictive_geometry_uncertainty import group_weights
from .trust_region_view_revision import zone_fit,source_gate
from .local_contrastive_revision import (D,MODES,REGS,make_inventory,merge,shuffle_positive,global_score,local_score,fit_local,global_refit,apply_local,ranks,winners,mrr,trust_choice)

ROOT_SHA='7ffd12ccd022a6156fe4230922d88a1c203a12c13d003e6e920886ba9e560aab'
ROOT_COMMIT='46b6584c9bdab5ffff017a1bf8b1f77814b17804'
PANELS=tuple(zip((380901,380907,380913,380921,380927,380933),('AB','DE','FQ','HI','MO','RS'),'CGKLPJ'))
GLOBAL_REGS=(.001,.01,.1,1.)
EVIDENCE=('actual','no_new','matched','shuffled')
SIMPLE=('bias','bias_linear','matched_simple')
LAMS=(.001,.01,.1,1.)

def root_module():
    from ..goa_orange_integration import contrastive_orientation as c
    if hashlib.sha256(Path(inspect.getfile(c)).read_bytes()).hexdigest()!=ROOT_SHA:raise ValueError('pinned G100/G101 operator source changed')
    return c

def timing(fn,n=1):
    a=[];v=None
    for _ in range(n):
        t=time.perf_counter();v=fn();a.append((time.perf_counter()-t)*1e3)
    return float(np.median(a)),v

def digest(a):
    x=np.ascontiguousarray(a,dtype='<f8');return hashlib.sha256(x.tobytes()).hexdigest()

def subset_inv(inv,m):
    from .local_contrastive_revision import Inventory
    return Inventory(*(getattr(inv,k)[m]for k in ('x','y','mask','t','actor','act','ids','candidate_ids')))

def stats(inv,s,rev,omit):
    rank=ranks(inv,s)
    def part(m):
        r=rank[m];g=inv.actor[m]
        return dict(n=len(r),actors=len(np.unique(g)),actor_mrr=float(group_weights(g)@(1/r))if len(r)else None,top1=int(np.sum(r==1)),
           mean_rank=float(group_weights(g)@r)if len(r)else None,per_actor={str(int(a)):float(np.mean(1/r[g==a]))for a in np.unique(g)})
    new=np.isin(inv.act,list(rev));out=part(np.ones(len(rank),bool));out['new']=part(new);out['old']=part(~new&(inv.act!=omit));out['omitted']=part(inv.act==omit)
    return out

def raw_affine(X,Y,g,fraction):
    w=group_weights(g);mx=w@X;my=w@Y;x=X-mx;y=Y-my;C=x.T@(w[:,None]*x);lam=fraction*max(float(np.trace(C)/D),1e-8)
    W=np.linalg.solve(C+lam*np.eye(D),x.T@(w[:,None]*y));return W,my-mx@W

def cca(X,Y,g,fraction,rank):
    w=group_weights(g);XX=X.T@(w[:,None]*X);YY=Y.T@(w[:,None]*Y)
    def isqrt(C):
        ev,U=np.linalg.eigh(C+fraction*max(np.trace(C)/len(C),1e-8)*np.eye(len(C)));return (U/np.sqrt(np.maximum(ev,1e-12)))@U.T
    L,R=isqrt(XX),isqrt(YY);u,s,v=np.linalg.svd(L@(X.T@(w[:,None]*Y))@R,full_matrices=False)
    return L@u[:,:rank],R@v[:rank].T

def raw_score(inv,mode,coef):
    x=inv.x;y=inv.y
    if mode=='raw_affine':x=x@coef[0]+coef[1]
    elif mode=='cca':x=x@coef[0];y=y@coef[1]
    return np.mean((x[:,None]-y)**2,axis=2)

def score_base(inv,mode,coef):
    return global_score(inv,coef,mode)if mode in ('cross_full','cross_diagonal')else raw_score(inv,mode,coef)

def fit_global_models(X,Y,g,calold,source,target,root):
    models={};records={}
    for mode in ('cross_full','cross_diagonal'):
        prep=root.dataset(X,Y,g,mode);options=[]
        for reg in GLOBAL_REGS:
            ms,m=timing(lambda:root.fit_contrastive(X,Y,g,mode=mode,source_view=source,target_view=target,reg=reg,maxiter=256,_prepared=prep))
            t=np.asarray(m.coefficients);s=global_score(calold,t,mode)
            # Exact root score feature parity on actual same actor fixed pool.
            q=0;valid=calold.mask[q];v=m.score(calold.x[q:q+1],calold.y[q,valid],source_view=source,target_view=target)[0]
            if np.max(abs(v-s[q,valid]))>1e-12:raise AssertionError('root directed score mismatch')
            options.append(dict(reg=reg,coef=t,mrr=mrr(calold,s,np.ones(len(s),bool)),ms=ms,converged=m.converged,steps=m.steps))
        best=max(options,key=lambda r:(r['mrr'],r['reg']));models[mode]=best['coef'];records[mode]={k:v for k,v in best.items()if k!='coef'}
        records[mode].update(coefficients=best['coef'].tolist(),numeric_bytes=best['coef'].nbytes,sha=digest(best['coef']),
          all_cal=[{k:v for k,v in r.items()if k!='coef'}for r in options])
    models['raw_identity']=None;records['raw_identity']=dict(numeric_bytes=0,mrr=mrr(calold,raw_score(calold,'raw_identity',None),np.ones(len(calold.x),bool)))
    for mode in ('raw_affine','cca'):
        opts=[]
        for lam in LAMS:
            for rank in ((0,)if mode=='raw_affine'else(1,3,6)):
                ms,coef=timing(lambda:raw_affine(X,Y,g,lam)if mode=='raw_affine'else cca(X,Y,g,lam,rank))
                s=raw_score(calold,mode,coef);opts.append(dict(lambda_=lam,rank=rank,coef=coef,mrr=mrr(calold,s,np.ones(len(s),bool)),ms=ms,numeric_bytes=sum(v.nbytes for v in coef)))
        best=max(opts,key=lambda r:(r['mrr'],-r['numeric_bytes'],r['lambda_']));models[mode]=best['coef'];records[mode]={k:v for k,v in best.items()if k!='coef'}
        records[mode].update(coefficients=[v.tolist()for v in best['coef']],all_cal=[{k:v for k,v in r.items()if k!='coef'}for r in opts])
    return models,records

def match_queries(z,actor,newids,poolmask,gate_all):
    used=set();out=[]
    for i in newids:
        ids=np.flatnonzero(poolmask&(actor==actor[i]));ids=np.asarray([j for j in ids if j not in used],int)
        if not len(ids):raise ValueError('same-actor equal-dose actual old match unavailable')
        good=ids[gate_all[ids]]
        if len(good):ids=good
        j=int(ids[np.argmin(np.sum((z[ids]-z[i])**2,axis=1))]);out.append(j);used.add(j)
    return np.asarray(out,int)

def prepare(actors,acts,ds,seed,rev,omit,source,root):
    target='watch'if source=='phone'else'phone';g=actors;isnew=np.isin(acts,list(rev));known=~isnew&(acts!=omit)
    people=np.random.default_rng(seed).permutation(np.unique(g))
    bm=np.isin(g,people[:17])&known;om=np.isin(g,people[17:27])&known
    nm=np.isin(g,people[27:35])&isnew;mp=np.isin(g,people[27:35])&(acts!=omit);mm=mp&known
    cm=np.isin(g,people[35:43])&(acts!=omit);co=cm&known;hm=np.isin(g,people[43:])
    if len(set(g[bm])|set(g[om])|set(g[nm])|set(g[cm])|set(g[hm]))!=sum(len(set(g[m]))for m in (bm,om,nm,cm,hm)):raise AssertionError('actor leakage')
    rawx=ds[source+'_invariant'];rawy=ds[target+'_invariant'];w=group_weights(g[bm]);xm=w@rawx[bm];xs=np.sqrt(w@((rawx[bm]-xm)**2));ym=w@rawy[bm];ys=np.sqrt(w@((rawy[bm]-ym)**2));xs=np.maximum(xs,1e-8);ys=np.maximum(ys,1e-8)
    X=(rawx-xm)/xs;Y=(rawy-ym)/ys
    calold=make_inventory(X,Y,g,acts,np.flatnonzero(co),co,seed+100)
    models,base_rec=fit_global_models(X[bm],Y[bm],g[bm],calold,source,target,root)
    base=models['cross_full'];cal=make_inventory(X,Y,g,acts,np.flatnonzero(cm),cm,seed+101);crev=np.isin(cal.act,list(rev))
    centroid,radius,zone_opts=zone_fit(X[nm],X[cm],g[cm],isnew[cm]);gate_all=source_gate(X,centroid,radius);gate=gate_all[cal.ids]
    if not gate_all[nm].all():raise AssertionError('credit source outside fixed observed zone')
    oldix=np.flatnonzero(om&gate_all);fallback=False
    if not len(oldix):oldix=np.flatnonzero(om);fallback=True
    oldinv=make_inventory(X,Y,g,acts,oldix,om,seed+102);newids=np.flatnonzero(nm)
    actual=make_inventory(X,Y,g,acts,newids,mp,seed+103)
    matchids=match_queries(X,g,newids,mm,gate_all);matched=make_inventory(X,Y,g,acts,matchids,mp,seed+103)
    if not np.array_equal(actual.actor,matched.actor)or not np.array_equal(actual.candidate_ids,matched.candidate_ids):raise AssertionError('same-dose actor/candidate set mismatch')
    sham,shuffled=shuffle_positive(actual)
    evidence={'actual':merge([oldinv,actual],[.5,.5]),'no_new':merge([oldinv],[1.]),'matched':merge([oldinv,matched],[.5,.5]),'shuffled':merge([oldinv,sham],[.5,.5])}
    basecal=global_score(cal,base);records={};proposals={};base_cal={}
    for mode,coef in models.items():base_cal[mode]=stats(cal,score_base(cal,mode,coef),rev,omit)
    for mode in MODES:
        for ev in EVIDENCE:
            inv,w0=evidence[ev];choices=[]
            for reg in ((.01,)if mode=='matched_simple'else REGS):
                ms,(theta,st)=timing(lambda:fit_local(inv,base,w0,mode,reg,seed))
                d=local_score(cal,theta,mode);best,opts=trust_choice(lambda a:apply_local(basecal,d,gate,a),basecal,cal,crev,gate)
                choices.append(dict(reg=reg,theta=theta,fit=st,fit_ms=ms,trust=best,steps=opts))
            r=max(choices,key=lambda a:(a['trust']['revised_mrr'],-a['trust']['alpha'],-a['reg']));theta=r['theta'];alpha=r['trust']['alpha']
            key=f'{mode}_{ev}';proposals[key]=(mode,theta,alpha)
            records[key]={k:v for k,v in r.items()if k!='theta'}
            records[key].update(coefficients=theta.tolist(),sha=digest(theta),cal=stats(cal,apply_local(basecal,local_score(cal,theta,mode),gate,alpha),rev,omit),
              evidence_queries=len(inv.x),evidence_comparisons=inv.comparisons,additional_numeric_bytes=theta.nbytes+D*8+8+8+1,
              all_reg=[dict(reg=q['reg'],fit=q['fit'],trust=q['trust'])for q in choices])
    # Strong global same-size refit from actual positive credit and all observed
    # bank/old lists, never held query/candidate labels. No local gate.
    bankinv=make_inventory(X,Y,g,acts,np.flatnonzero(bm),bm,seed+104);oldall=make_inventory(X,Y,g,acts,np.flatnonzero(om),om,seed+102)
    ri,rw=merge([bankinv,oldall,actual]);ms,(refit,st)=timing(lambda:global_refit(ri,base,rw,base_rec['cross_full']['reg']))
    best,opts=trust_choice(lambda a:global_score(cal,base+a*(refit-base)),basecal,cal,crev,np.ones(len(cal.x),bool))
    ref=dict(coef=refit,fit=st,fit_ms=ms,trust=best,trust_all=opts,cal_full=stats(cal,global_score(cal,refit),rev,omit),
        cal_trust=stats(cal,global_score(cal,base+best['alpha']*(refit-base)),rev,omit),queries=len(ri.x),comparisons=ri.comparisons)
    primary=max(('rank1_actual','diag_actual'),key=lambda k:records[k]['cal']['new']['actor_mrr']);mode=primary.removesuffix('_actual')
    simple=max((f'{n}_actual'for n in SIMPLE),key=lambda k:records[k]['cal']['new']['actor_mrr'])
    credit=max((f'{mode}_{e}'for e in ('no_new','matched','shuffled')),key=lambda k:records[k]['cal']['new']['actor_mrr'])
    base_ctrl=max(base_cal,key=lambda k:base_cal[k]['new']['actor_mrr'])
    candidates={simple:records[simple]['cal'],credit:records[credit]['cal'],'base:'+base_ctrl:base_cal[base_ctrl],
        'global_refit':ref['cal_full'],'global_refit_trust':ref['cal_trust']}
    strongest=max(candidates,key=lambda k:candidates[k]['new']['actor_mrr'])
    return dict(models=models,base_records=base_rec,base_cal=base_cal,records=records,proposals=proposals,refit=ref,primary=primary,simple=simple,credit=credit,strongest=strongest,source=source,target=target,
       X=X,Y=Y,gate_all=gate_all,hm=hm,cal=cal,calold=calold,centroid=centroid,radius=radius,zone_opts=zone_opts,scales=[v.tolist()for v in (xm,xs,ym,ys)],people=people.tolist(),
       bank_queries=int(bm.sum()),old_credit_total=int(om.sum()),old_local_queries=len(oldix),old_fallback=fallback,new_queries=len(newids),matched_inside=int(gate_all[matchids].sum()),
       new_receipts=[(int(g[i]),str(acts[i]))for i in newids],matched_receipts=[(int(g[i]),str(acts[i]))for i in matchids],shuffled=shuffled,
       credit_inventory_digests={k:v[0].digest for k,v in evidence.items()},actual_pool_comparisons=actual.comparisons,match_pool_comparisons=matched.comparisons)

def score_sparse(inv,base,theta,mode,gate,alpha):
    s=np.array(base,copy=True)
    if alpha and np.any(gate):s[gate]+=alpha*local_score(subset_inv(inv,gate),theta,mode)
    return s

def held_eval(f,g,acts,seed,rev,omit):
    hm=f['hm'];inv=make_inventory(f['X'],f['Y'],g,acts,np.flatnonzero(hm),hm,seed+105);gate=f['gate_all'][inv.ids];new=np.isin(inv.act,list(rev));old=~new&(inv.act!=omit);protected=~gate
    base={};base_stats={}
    for mode,coef in f['models'].items():
        ms,s=timing(lambda:score_base(inv,mode,coef),3);base[mode]=s;base_stats[mode]=dict(stats=stats(inv,s,rev,omit),read_ms=ms,comparisons=inv.comparisons)
    S=base['cross_full'];R=ranks(inv,S);W=winners(inv,S);out={}
    for key,(mode,theta,alpha)in f['proposals'].items():
        ms,s=timing(lambda:score_sparse(inv,global_score(inv,f['models']['cross_full']),theta,mode,gate,alpha),3)
        if S[protected].tobytes()!=s[protected].tobytes()or not np.array_equal(R[protected],ranks(inv,s)[protected]):raise AssertionError('protected candidate scores/ranks changed')
        d=local_score(inv,theta,mode);aa=f['proposals'][f'{mode}_actual'][2]
        out[key]=dict(stats=stats(inv,s,rev,omit),protected_queries=int(protected.sum()),protected_scores=int(inv.mask[protected].sum()),protected_padding_scores=int(S[protected].size),
          affected_queries=int(gate.sum()),affected_rank_changed=int(np.sum((R!=ranks(inv,s))&gate)),
          old_winner_change=float(group_weights(inv.actor[old])@(winners(inv,s)[old]!=W[old])),read_ms=ms,comparisons=inv.comparisons,
          local_correction_comparisons=int(inv.mask[gate].sum())if alpha else 0,
          full_alpha=stats(inv,apply_local(S,d,gate,1.),rev,omit),fixed_actual_alpha=stats(inv,apply_local(S,d,gate,aa),rev,omit))
    ref=f['refit'];basecoef=f['models']['cross_full'];refstats={}
    for name,alpha in [('global_refit',1.),('global_refit_trust',ref['trust']['alpha'])]:
        ms,s=timing(lambda:global_score(inv,basecoef+alpha*(ref['coef']-basecoef)),3)
        refstats[name]=dict(stats=stats(inv,s,rev,omit),read_ms=ms,comparisons=inv.comparisons,old_winner_change=float(group_weights(inv.actor[old])@(winners(inv,s)[old]!=W[old])),
          outside_zone_changed_queries=int(np.sum(np.any(s!=S,axis=1)&protected)))
    def get_compare(name,sp):
        if name.startswith('base:'):return f['base_cal'][name[5:]]if sp=='cal'else base_stats[name[5:]]['stats']
        if name.startswith('global_refit'):return ref['cal_full'if name=='global_refit'else'cal_trust']if sp=='cal'else refstats[name]['stats']
        return f['records'][name]['cal']if sp=='cal'else out[name]['stats']
    def compare(a,b):
        rr={}
        for sp in ('cal','held'):
            x=get_compare(a,sp)['new'];y=get_compare(b,sp)['new'];gain=x['actor_mrr']-y['actor_mrr']
            wins=sum(x['per_actor'][k]>y['per_actor'][k] for k in y['per_actor'])
            rr[sp]=dict(gain=gain,actors_improved=wins,actors=y['actors'],pass_gate=bool(gain>=.02 and wins>y['actors']/2))
        rr['joint']=rr['cal']['pass_gate']and rr['held']['pass_gate'];return rr
    a=f['primary'];simple=compare(a,f['simple']);credit=compare(a,f['credit']);strong=compare(a,f['strongest'])
    old_drop=out[a]['stats']['old']['actor_mrr']-base_stats['cross_full']['stats']['old']['actor_mrr']
    rec=f['records'][a];joint=bool(rec['fit']['converged']and rec['trust']['alpha']>0 and simple['joint']and credit['joint']and strong['joint']and old_drop>=-.02)
    return dict(inventory_digest=inv.digest,base=base_stats,updates=out,global_refits=refstats,gate_queries=int(gate.sum()),new_gate_queries=int(np.sum(gate&new)),new_queries=int(new.sum()),
       old_gate_queries=int(np.sum(gate&old)),old_queries=int(old.sum()),omitted_gate_queries=int(np.sum(gate&(inv.act==omit))),omitted_queries=int(np.sum(inv.act==omit)),
       gates=dict(simple=simple,credit=credit,strongest=strong,old_mrr_change=old_drop,joint=joint))

def panel(actors,acts,ds,seed,rev,omit,root):
    t=time.perf_counter();f=[prepare(actors,acts,ds,seed,rev,omit,source,root)for source in ('phone','watch')]
    out=[]
    for i,v in enumerate(f):
        other=f[1-i];hm=other['hm'];oi=make_inventory(other['X'],other['Y'],actors,acts,np.flatnonzero(hm),hm,seed+105)
        b=global_score(oi,other['models']['cross_full']);h=held_eval(v,actors,acts,seed,rev,omit);a=global_score(oi,other['models']['cross_full'])
        if a.tobytes()!=b.tobytes():raise AssertionError('opposite role score changed')
        rec={k:x for k,x in v.items()if k not in ('models','proposals','refit','X','Y','gate_all','hm','cal','calold','centroid')}
        ref={k:x for k,x in v['refit'].items()if k!='coef'};ref['coefficients']=v['refit']['coef'].tolist()
        rec.update(refit=ref,cal_digest=v['cal'].digest,calold_digest=v['calold'].digest,centroid=v['centroid'].tolist(),held=h,opposite_protected_scores=oi.comparisons)
        out.append(rec)
    return dict(seed=seed,revised=rev,omitted=omit,views=out,wall_seconds=time.perf_counter()-t)

def run(path,out,panel_index=None,resume=False):
    root=root_module();actors,acts,ds=load(path);rows=[]
    if resume:
        old=json.loads(out.read_text());rows=old['panels']
        if old['source']!=SOURCE_SHA or old['root_sha']!=ROOT_SHA:raise ValueError('source changed')
    keys={r['seed']for r in rows}
    for i,(seed,rev,omit)in enumerate(PANELS):
        if (panel_index is not None and i!=panel_index)or seed in keys:continue
        r=panel(actors,acts,ds,seed,rev,omit,root);rows.append(r)
        obj=dict(source=SOURCE_SHA,archive=INNER_SHA,extractor=EXTRACT_SHA,root_sha=ROOT_SHA,root_commit=ROOT_COMMIT,pairs=len(actors),participants=len(np.unique(actors)),panels=rows)
        t=out.with_name(out.name+'.tmp');t.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));t.replace(out)
        print(seed,rev,omit,[(v['source'],v['primary'],v['records'][v['primary']]['trust']['alpha'],v['held']['gates'])for v in r['views']],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--descriptors',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args();run(args.descriptors,args.out,args.panel,args.resume)
