"""Fresh WISDM explicit paired endpoint displacement geometry.
Same actor/activity coarse view association, not synchronous/causal.
"""
import argparse,json
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from time import perf_counter
import numpy as np
from .relation_orientation import Endpoint,DirectedRelation,fit_relation,direction_cosine,diagnostic_scores,qualify,qualify_context_pairs
from .benchmark_wisdm_interspace import weights,moments
from .prepare_chain_shards import file_hash

CACHE_SHA='e576fbf211d496a4b448a5f45d11b8cc8771fef955be8e410196415c5b48c316'
OUTER_SHA='6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469'
INNER_SHA='1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695'
SEEDS=(20011,20021,20023,20029,20047,20051);LAMBDAS=(.001,.01,.1,1.)
ARMS=('zero','identity','endpoint','global','gated','random_gate','linear_context','pair_mean','pair_residual')

def endpoint_sha(u,a,view,x):
    return sha256(json.dumps((int(u),str(a),view),separators=(',',':')).encode()+np.asarray(x,dtype='<f8').tobytes()).hexdigest()

def prepare(cache,out):
    raw=cache.read_bytes();assert sha256(raw.rstrip(b'\n')).hexdigest()==CACHE_SHA;data=json.loads(raw);assert data['outer_sha']==OUTER_SHA and data['inner_sha']==INNER_SHA
    rows=data['rows'];actors=sorted({v['person']for v in rows});acts=sorted({v['activity']for v in rows});out.mkdir(parents=True,exist_ok=True);cases=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed);g=rng.permutation(actors);a=rng.permutation(acts);F,C,H=tuple(map(int,g[:24])),tuple(map(int,g[24:36])),tuple(map(int,g[36:]));known=tuple(map(str,a[:12]))
        for source,target in [('phone','watch'),('watch','phone')]:
            stem=f'{seed}-{source}';src={};targets={};counts=[]
            for name,group in [('fit',F),('cal',C),('held',H)]:
                rr=sorted([v for v in rows if v['person']in group and (name=='held'or v['activity']in known)],key=lambda v:(v['person'],v['activity']))
                X=np.asarray([np.mean(v[source+'_invariant'],axis=0)for v in rr]);Y=np.asarray([np.mean(v[target+'_invariant'],axis=0)for v in rr]);gg=np.asarray([v['person']for v in rr]);aa=np.asarray([v['activity']for v in rr]);ids=np.asarray([f'{u}:{a}'for u,a in zip(gg,aa,strict=True)]);hashes=np.asarray([endpoint_sha(u,a,source,x)for u,a,x in zip(gg,aa,X,strict=True)])
                src.update({name+'_x':X,name+'_g':gg,name+'_a':aa,name+'_ids':ids,name+'_hash':hashes});p=out/(stem+'-'+name+'-target.npz');np.savez(p,y=Y,ids=ids);targets.update({name+'_target':p.name,name+'_sha':file_hash(p)})
                counts.append((name,len(X),len(set(gg)),len(set(aa))))
            p=out/(stem+'-src.npz');np.savez(p,**src);cases.append(dict(seed=seed,source=source,target=target,fit=F,cal=C,held=H,known=known,source_file=p.name,source_sha=file_hash(p),counts=counts,**targets))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.wisdm.relation-orientation.v1',outer_sha=OUTER_SHA,inner_sha=INNER_SHA,cache_sha=CACHE_SHA,cases=cases),sort_keys=True,indent=2))

def pair_indices(g,a):
    ix=[];jx=[];ctx=[];gg=[]
    for u in sorted(set(g)):
        ids=sorted(np.flatnonzero(g==u),key=lambda i:a[i])
        if len(set(a[ids]))!=len(ids):raise ValueError('duplicate endpoint context')
        for i,j in combinations(ids,2):
            ix.append(i);jx.append(j);ctx.append((str(a[i]),str(a[j])));gg.append(int(u))
    return np.asarray(ix),np.asarray(jx),np.asarray(gg),tuple(ctx)

def normalization(X,Y,g):
    w=weights(g);xm,xs=moments(X,w);ym,ys=moments(Y,w);return xm,xs,ym,ys

def arrays(X,Y,g,a,norm):
    xm,xs,ym,ys=norm;X=(X-xm)/xs;Y=(Y-ym)/ys;i,j,gg,ctx=pair_indices(g,a)
    return X[i],X[j],Y[i],Y[j],gg,ctx

def select_models(X,Y,g,a,seed):
    groups=sorted(set(g));rng=np.random.default_rng(seed);folds=np.array_split(rng.permutation(groups),4);arms=tuple(k for k in ARMS if k not in ('zero','identity'));loss={k:{l:[]for l in LAMBDAS}for k in arms}
    t=perf_counter()
    for fold in folds:
        v=np.isin(g,fold);tmask=~v;norm=normalization(X[tmask],Y[tmask],g[tmask]);tr=arrays(X[tmask],Y[tmask],g[tmask],a[tmask],norm);va=arrays(X[v],Y[v],g[v],a[v],norm);vx1,vx2,vy1,vy2,vg,vc=va;w=weights(vg)
        for k in arms:
            for l in LAMBDAS:
                m=fit_relation(k,*tr,l,seed=seed);p=m.predict(vx1,vx2,vc);loss[k][l].append(float(w@np.mean((p-(vy2-vy1))**2,axis=1)))
    cvms=1000*(perf_counter()-t);norm=normalization(X,Y,g);tr=arrays(X,Y,g,a,norm);models={}
    for k in ARMS:
        l=0. if k not in arms else min(LAMBDAS,key=lambda l:(np.mean(loss[k][l]),l));t=perf_counter();m=fit_relation(k,*tr,l,seed=seed);models[k]=(m,1000*(perf_counter()-t))
    # Strong unknown-context fallback: selected global displacement map,
    # never the residual map trained on centered within-known-pair effects.
    for k in ('pair_mean','pair_residual'):
        m,ms=models[k];G=models['global'][0].matrix
        models[k]=(replace(m,matrix=G)if k=='pair_mean'else replace(m,fallback_matrix=G),ms)
    return norm,models,cvms,len(tr[0])

def weighted_metrics(p,y,g,selected=None):
    if selected is None:selected=np.ones(len(g),bool)
    sel=np.asarray(selected,bool);w=weights(g);cos,valid=direction_cosine(p,y);correct=valid&(cos>=np.sqrt(.5));mass=float(w[sel].sum())
    if not sel.any():return dict(rows=0,coverage=0.,rms=None,mean_angle=None,correct45=None,target_direction_invalid=0,served_groups=0)
    v=sel&valid;vm=w[v].sum()
    return dict(rows=int(sel.sum()),coverage=mass,rms=float(np.sqrt((w[sel]@np.mean((p[sel]-y[sel])**2,axis=1))/mass)),mean_angle=float(w[v]@np.degrees(np.arccos(cos[v]))/vm)if vm else None,correct45=float(w[sel&correct].sum()/mass),target_direction_invalid=int((sel&(np.linalg.norm(y,axis=1)<=.05)).sum()),served_groups=len(set(g[sel])))

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def target(name):
        p=root/meta[name+'_target'];assert file_hash(p)==meta[name+'_sha']
        with np.load(p,allow_pickle=False)as f:assert np.array_equal(f['ids'],s[name+'_ids']);return f['y']
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];Y=target('fit');assert not set(g)&set(s['cal_g'])and not set(g)&set(s['held_g'])and not set(s['cal_g'])&set(s['held_g']);norm,models,cvms,nfit=select_models(X,Y,g,a,meta['seed']+(0 if meta['source']=='phone'else 100003))
    def src(name):
        xx=s[name+'_x'];gg=s[name+'_g'];aa=s[name+'_a'];hs=s[name+'_hash'];E=tuple(Endpoint(int(u),str(a),meta['source'],str(h),tuple(x))for u,a,h,x in zip(gg,aa,hs,xx,strict=True))
        assert all(e.source_sha==endpoint_sha(e.actor,e.context,e.view,e.coordinate)for e in E)
        i,j,G,ctx=pair_indices(gg,aa);rels=tuple(DirectedRelation(E[i0],E[j0])for i0,j0 in zip(i,j,strict=True));xm,xs,ym,ys=norm;xx=(xx-xm)/xs
        return xx[i],xx[j],G,ctx,i,j,tuple(sha256((e.first.source_sha+e.second.source_sha).encode()).hexdigest()for e in rels)
    c1,c2,cg,cc,ci,cj,ch=src('cal');h1,h2,hg,hc,hi,hj,hh=src('held')
    pred={};digest=sha256();max_reverse=0.
    for k,(m,ms) in models.items():
        t=perf_counter();cp=m.predict(c1,c2,cc);hp=m.predict(h1,h2,hc);elapsed=1000*(perf_counter()-t);rev=m.predict(h2,h1,tuple((b,a)for a,b in hc));max_reverse=max(max_reverse,float(np.max(abs(hp+rev))));assert np.allclose(hp,-rev,rtol=0,atol=1e-10)
        pred[k]=(cp,hp,elapsed);digest.update(cp.tobytes());digest.update(hp.tobytes())
    scores={}
    for k in ('gated','global','pair_mean','pair_residual'):
        C,H=pred[k][:2];p=diagnostic_scores(pred['gated'][0],pred['global'][0],models['gated'][0],c1,c2);q=diagnostic_scores(pred['gated'][1],pred['global'][1],models['gated'][0],h1,h2)
        p['predicted_norm']=np.linalg.norm(C,axis=1);q['predicted_norm']=np.linalg.norm(H,axis=1)
        p['random']=np.asarray([int(v[:16],16)/2**64 for v in ch]);q['random']=np.asarray([int(v[:16],16)/2**64 for v in hh]);scores[k]=(p,q)
        for a,b in zip(p.values(),q.values(),strict=True):digest.update(a.tobytes());digest.update(b.tobytes())
    commit=digest.hexdigest();CY=target('cal');HY=target('held');ym,ys=norm[2:];CY=(CY-ym)/ys;HY=(HY-ym)/ys;cy=CY[cj]-CY[ci];hy=HY[hj]-HY[hi]
    known=set(meta['known']);masks={'known_pair':np.asarray([a in known and b in known for a,b in hc]),'mixed_pair':np.asarray([(a in known)!=(b in known) for a,b in hc]),'new_pair':np.asarray([a not in known and b not in known for a,b in hc])};rows=[];diag=[]
    for k,(cp,hp,ms) in pred.items():
        model,fitms=models[k];cm=weighted_metrics(cp,cy,cg)
        for scope,mask in masks.items():
            w=weighted_metrics(hp[mask],hy[mask],hg[mask]);rows.append(dict(seed=meta['seed'],source=meta['source'],scope=scope,arm=k,cal=cm,held=w,model_bytes=model.model_bytes,normalization_bytes=sum(v.nbytes for v in norm),fit_ms=fitms,cv_all_ms=cvms,read_cal_held_ms=ms,ridge=model.fraction,source_fit_endpoints=len(X),source_fit_relations=nfit,source_query_endpoints=len(s['held_x']),source_query_relations=len(hg),source_fit_bytes=X.nbytes,source_query_bytes=s['held_x'].nbytes,fit_target_bytes=Y.nbytes,cal_target_bytes=CY.nbytes,held_audit_bytes=HY.nbytes,execution_permitted=False))
    for k,(C,H) in scores.items():
        cp,hp=pred[k][:2];co,valid=direction_cosine(cp,cy);good=valid&(co>=np.sqrt(.5))
        for name,cscore in C.items():
            threshold=qualify(cscore,good,cg,accuracy=.8,min_groups=8);calmask=cscore>=threshold if threshold is not None else np.zeros(len(cg),bool);cm=weighted_metrics(cp,cy,cg,calmask)
            for scope,mask in masks.items():
                hscore=H[name][mask];hmask=hscore>=threshold if threshold is not None else np.zeros(mask.sum(),bool);w=weighted_metrics(hp[mask],hy[mask],hg[mask],hmask)
                # Retrospective same 50% group-mass subset only for diagnostic
                # ranking comparison, never a deployment/calibration policy.
                wg=weights(hg[mask]);order=np.argsort(-hscore,kind='stable');n=min(len(order),int(np.searchsorted(np.cumsum(wg[order]),.5))+1);sel=np.zeros(len(order),bool);sel[order[:n]]=True;balanced=weighted_metrics(hp[mask],hy[mask],hg[mask],sel)
                diag.append(dict(seed=meta['seed'],source=meta['source'],scope=scope,arm=k,diagnostic=name,threshold=threshold,cal=cm,held=w,operational=w if scope=='known_pair'else weighted_metrics(hp[mask],hy[mask],hg[mask],np.zeros(mask.sum(),bool)),retrospective_half=balanced,execution_permitted=False))
        pairs=qualify_context_pairs(cc,good,cg,accuracy=.8,min_groups=8);calmask=np.asarray([tuple(sorted(v))in pairs for v in cc]);cm=weighted_metrics(cp,cy,cg,calmask)
        for scope,mask in masks.items():
            hctx=np.asarray([tuple(sorted(v))in pairs for v in hc]);sel=hctx[mask];w=weighted_metrics(hp[mask],hy[mask],hg[mask],sel)
            # Equal observed held coverage diagnostic versus simple magnitude.
            wg=weights(hg[mask]);order=np.argsort(-H['predicted_norm'][mask],kind='stable');mass=float(wg[sel].sum());n=min(len(order),int(np.searchsorted(np.cumsum(wg[order]),mass))+1)if mass>0 else 0;matched=np.zeros(len(order),bool);matched[order[:n]]=True;balanced=weighted_metrics(hp[mask],hy[mask],hg[mask],matched)
            diag.append(dict(seed=meta['seed'],source=meta['source'],scope=scope,arm=k,diagnostic='typed_context_pair',threshold=.8 if pairs else None,qualified_context_pairs=len(pairs),cal=cm,held=w,operational=w,matched_norm=balanced,execution_permitted=False))
    return dict(seed=meta['seed'],source=meta['source'],prediction_commitment=commit,max_antisymmetry_error=max_reverse,rows=rows,diagnostics=diag)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.cache:prepare(a.cache,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:
        cases.append(case(a.shards,c));print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
