"""Actual and controlled FIT endpoint missingness; exact paired estimand."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from itertools import combinations
from collections import defaultdict
import numpy as np
from .factorized_relation_atlas import ObservedEndpoint,FactorizedAtlas,DenseAtlas,ExemplarAtlas,StaticEndpointAtlas,HybridMaskedAtlas
from .benchmark_relation_orientation import normalization,arrays,pair_indices,weighted_metrics,LAMBDAS,endpoint_sha
from .relation_orientation import fit_relation,direction_cosine,qualify_context_pairs
from .benchmark_wisdm_interspace import weights
from .prepare_chain_shards import file_hash

MODES=('actual','random10','random30','source_asymmetric','complementary')

def availability(X,g,a,mode,seed):
    if mode=='actual':return np.ones(len(g),bool)
    rng=np.random.default_rng(seed+300019);keep=np.ones(len(g),bool)
    if mode in ('random10','random30'):return rng.random(len(g))>=(.1 if mode=='random10'else .3)
    acts=sorted(set(a));groups=sorted(set(g))
    if mode=='source_asymmetric':
        for c in acts[::2]:
            ix=np.flatnonzero(a==c);norm=np.linalg.norm(X[ix],axis=1);order=np.argsort(norm,kind='stable');keep[ix[order[len(order)//2:]]]=False
        return keep
    if mode=='complementary':
        left=set(groups[:len(groups)//2]);first=set(acts[::2])
        return np.asarray([(u in left)==(c in first)for u,c in zip(g,a,strict=True)])
    raise ValueError('explicit missingness policy')

def fit_global_utility(X,Y,g,a,seed):
    rng=np.random.default_rng(seed);groups=sorted(set(g));folds=np.array_split(rng.permutation(groups),min(4,len(groups)));fold_data=[];loss={l:[]for l in LAMBDAS}
    for f in folds:
        v=np.isin(g,f)
        if not v.any()or not (~v).any():continue
        norm=normalization(X[~v],Y[~v],g[~v]);tr=arrays(X[~v],Y[~v],g[~v],a[~v],norm);va=arrays(X[v],Y[v],g[v],a[v],norm)
        if not len(tr[0])or not len(va[0]):continue
        vx1,vx2,vy1,vy2,vg,vc=va;w=weights(vg);direct={};T=tr[3]-tr[2]
        for key in sorted(set(tr[-1])):
            m=np.asarray([z==key for z in tr[-1]]);direct[key]=weights(tr[-2][m])@T[m]
        fold_data.append((tr,va,direct))
        for l in LAMBDAS:
            m=fit_relation('global',*tr,l,seed=seed);p=m.predict(vx1,vx2,vc);loss[l].append(float(w@np.mean((p-(vy2-vy1))**2,axis=1)))
    l=min(LAMBDAS,key=lambda l:(np.mean(loss[l])if loss[l]else np.inf,l));gains=defaultdict(list)
    for tr,va,direct in fold_data:
        vx1,vx2,vy1,vy2,vg,vc=va;T=vy2-vy1;m=fit_relation('global',*tr,l,seed=seed);p=m.predict(vx1,vx2,vc);err=np.mean((p-T)**2,axis=1)
        for i,k in enumerate(vc):
            if k in direct:gains[k].append(float(err[i]-np.mean((direct[k]-T[i])**2)))
    norm=normalization(X,Y,g);tr=arrays(X,Y,g,a,norm);m=fit_relation('global',*tr,l,seed=seed)
    return norm,m,{k:float(np.mean(v))for k,v in gains.items()}

def build_records(X,Y,g,a,source_view,target_view,source_hashes,norm):
    z=(Y-norm[2])/norm[3]
    return tuple(ObservedEndpoint(int(u),str(c),str(h),endpoint_sha(u,c,target_view,y),tuple(v))for u,c,h,y,v in zip(g,a,source_hashes,Y,z,strict=True))

def benchmark_build(records,min_groups,utility):
    methods={}
    for name,fn in [('factorized',lambda:FactorizedAtlas(records,min_groups)),('dense',lambda:DenseAtlas(records,min_groups)),('exemplar',lambda:ExemplarAtlas(records,min_groups)),('static',lambda:StaticEndpointAtlas(records,min_groups)),('packed',lambda:HybridMaskedAtlas(records,min_groups,hybrid=False)),('hybrid',lambda:HybridMaskedAtlas(records,min_groups))]:
        start=perf_counter();m=fn();methods[name]=(m,1000*(perf_counter()-start))
    f=methods['factorized'][0]
    for name,util in [('dense_budget_support',None),('dense_budget_utility',utility)]:
        start=perf_counter();m=DenseAtlas(records,min_groups,budget=f.model_bytes,utility=util);methods[name]=(m,1000*(perf_counter()-start));assert m.model_bytes<=f.model_bytes
    for name,util in [('dense_hybrid_budget_support',None),('dense_hybrid_budget_utility',utility)]:
        start=perf_counter();m=DenseAtlas(records,min_groups,budget=methods['hybrid'][0].model_bytes,utility=util);methods[name]=(m,1000*(perf_counter()-start));assert m.model_bytes<=methods['hybrid'][0].model_bytes
    return methods

def bench_queries(methods):
    f=methods['factorized'][0];keys=tuple(combinations(f.contexts,2));stats={};oracle={k:f.query(*k)for k in keys};parity=0;static_diff=[]
    for k in keys:
        d=methods['dense'][0].query(*k);e=methods['exemplar'][0].query(*k);assert oracle[k]==d==e==methods['packed'][0].query(*k)==methods['hybrid'][0].query(*k);parity+=4
        if d.status=='numeric_candidate_only':
            s=methods['static'][0].query(*k);static_diff.append(float(np.sqrt(np.mean((np.asarray(s.displacement)-d.displacement)**2))))
            for name in ('factorized','dense','exemplar','packed','hybrid'):
                q=methods[name][0].query(k[1],k[0]);assert np.array_equal(np.asarray(q.displacement),-np.asarray(d.displacement));assert q.actors==d.actors
    for name,(m,buildms)in methods.items():
        values={};times=[]
        for evidence in (False,True):
            t=perf_counter()
            for _ in range(5):
                for k in keys:values[k]=m.query(*k,with_evidence=evidence)
            times.append(1000*(perf_counter()-t)/(5*len(keys)))
        stats[name]=dict(model_bytes=m.model_bytes,manifest_bytes=m.manifest_bytes,mask_cache_bytes=m.mask_cache_bytes,total_logical_bytes=m.model_bytes+m.manifest_bytes+m.mask_cache_bytes,setup_ms=buildms,mean_pair_query_ms=times[0],mean_pair_receipt_ms=times[1],allocated_pairs=sum(z.status in ('numeric_candidate_only','unmatched_endpoint_estimate')for z in values.values()),possible_pairs=len(keys),eligible_pairs=f.pair_count,raw_exemplar_count=len(m.raw)if hasattr(m,'raw')else len(m.values)if name=='exemplar'else 0,sum_slots=len(m.sums)if hasattr(m,'sums')else 0)
    return stats,parity,float(np.mean(static_diff))if static_diff else None,max(static_diff)if static_diff else None

def revision_audit(records,min_groups):
    f=FactorizedAtlas(records,min_groups);keys=tuple(combinations(f.contexts,2));old=records[0];x=list(old.coordinate);x[0]+=.125;new=ObservedEndpoint(old.actor,old.context,old.source_sha,sha256((old.target_sha+'controlled-value-revision').encode()).hexdigest(),tuple(x));before={k:f.query(*k)for k in keys};t=perf_counter();cost=f.revise_value(old,new);revms=1000*(perf_counter()-t);rr=(new,*records[1:]);t=perf_counter();fresh=DenseAtlas(rr,min_groups);rebuildms=1000*(perf_counter()-t)
    unchanged=changed=0
    for k in keys:
        p=f.query(*k);assert p==fresh.query(*k)
        if old.context not in k or old.actor not in p.actors:assert p==before[k]
        if p==before[k]:unchanged+=1
        else:changed+=1
    return dict(changed=changed,unchanged=unchanged,pairs=len(keys),revision_ms=revms,dense_rebuild_ms=rebuildms,**cost)

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def target(name):
        p=root/meta[name+'_target'];assert file_hash(p)==meta[name+'_sha']
        with np.load(p,allow_pickle=False)as f:assert np.array_equal(f['ids'],s[name+'_ids']);return f['y']
    X=s['fit_x'];Y=target('fit');g=s['fit_g'];a=s['fit_a'];hashes=s['fit_hash'];assert not set(g)&set(s['cal_g'])and not set(g)&set(s['held_g'])and not set(s['cal_g'])&set(s['held_g'])
    cX=s['cal_x'];hX=s['held_x'];ci,cj,cg,cc=pair_indices(s['cal_g'],s['cal_a']);hi,hj,hg,hc=pair_indices(s['held_g'],s['held_a']);known=set(meta['known']);masks={'known_pair':np.asarray([a in known and b in known for a,b in hc]),'mixed_pair':np.asarray([(a in known)!=(b in known) for a,b in hc]),'new_pair':np.asarray([a not in known and b not in known for a,b in hc])};min_groups=5 if len(set(g))>=20 else 3
    variants=[];digest=sha256()
    for mode in MODES:
        keep=availability(X,g,a,mode,meta['seed']);start=perf_counter();norm,global_model,utility=fit_global_utility(X[keep],Y[keep],g[keep],a[keep],meta['seed']+(0 if meta['source']=='phone'else 100003));fit_ms=1000*(perf_counter()-start)
        records=build_records(X[keep],Y[keep],g[keep],a[keep],meta['source'],meta['target'],hashes[keep],norm);methods=benchmark_build(records,min_groups,utility);stats,parity,smean,smax=bench_queries(methods);rev=revision_audit(records,min_groups)
        c=(cX-norm[0])/norm[1];h=(hX-norm[0])/norm[1];gp=global_model.predict(c[ci],c[cj],cc);gh=global_model.predict(h[hi],h[hj],hc);outputs={}
        for name,(m,_) in methods.items():
            t=perf_counter();# one ephemeral explicit pair lookup per request; no persistent pair caching
            keys=sorted(set((*cc,*hc)));by={}
            for k in keys:
                if all(v in m.context_index for v in k):
                    z=m.query(*k,with_evidence=False)
                    if z.status in ('numeric_candidate_only','unmatched_endpoint_estimate'):by[k]=z.displacement
            cp=gp.copy();hp=gh.copy()
            for i,k in enumerate(cc):
                if k in by:cp[i]=by[k]
            for i,k in enumerate(hc):
                if k in by:hp[i]=by[k]
            ms=1000*(perf_counter()-t);outputs[name]=(cp,hp,by,ms);digest.update(cp.tobytes());digest.update(hp.tobytes())
        for name in ('dense','exemplar','packed','hybrid'):
            assert np.array_equal(outputs[name][0],outputs['factorized'][0])and np.array_equal(outputs[name][1],outputs['factorized'][1])
        outputs['global']=(gp,gh,{},0.);digest.update(gp.tobytes());digest.update(gh.tobytes());variants.append((mode,norm,global_model,fit_ms,keep,methods,stats,parity,smean,smax,rev,outputs))
    commit=digest.hexdigest();CY=target('cal');HY=target('held');rows=[];details=[]
    for mode,norm,global_model,fitms,keep,methods,stats,parity,smean,smax,rev,outputs in variants:
        cy=(CY[cj]-CY[ci])/norm[3];hy=(HY[hj]-HY[hi])/norm[3];factor=methods['factorized'][0];details.append(dict(seed=meta['seed'],source=meta['source'],mode=mode,fit_endpoints_original=len(X),fit_endpoints_admitted=int(keep.sum()),fit_groups_admitted=len(set(g[keep])),contexts=len(factor.contexts),mask_classes=len(factor.classes),exact_pair_checks=parity,static_discrepancy_mean=smean,static_discrepancy_max=smax,revision=rev,methods=stats,global_model_bytes=global_model.model_bytes,normalization_bytes=sum(v.nbytes for v in norm),fit_global_cv_ms=fitms))
        for name,(cp,hp,by,ms) in outputs.items():
            co,v=direction_cosine(cp,cy);good=v&(co>=np.sqrt(.5));qual=qualify_context_pairs(cc,good,cg,accuracy=.8,min_groups=8)
            # Exact paired support required: unmatched static estimate and
            # global fallback are separate numerical controls, never direct
            # context authority. No unseen pair qualified.
            direct_qual={k:v for k,v in qual.items()if k in by}if name not in ('static','global')else {}
            calmask=np.asarray([v in direct_qual for v in cc]);cm=weighted_metrics(cp,cy,cg,calmask)
            for scope,mask in masks.items():
                direct=np.asarray([v in by for v in hc])[mask];sel=np.asarray([v in direct_qual for v in hc])[mask];w=weighted_metrics(hp[mask],hy[mask],hg[mask]);q=weighted_metrics(hp[mask],hy[mask],hg[mask],sel)
                rows.append(dict(seed=meta['seed'],source=meta['source'],mode=mode,scope=scope,arm=name,held=w,typed_cal=cm,typed_held=q,direct_pairs=len(by),direct_relation_rows=int(direct.sum()),qualified_pairs=len(direct_qual),model_bytes=stats[name]['model_bytes']if name in stats else 0,global_fallback_bytes=global_model.model_bytes,query_batch_ms=ms,execution_permitted=False))
    return dict(seed=meta['seed'],source=meta['source'],prediction_commitment=commit,details=details,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:cases.append(case(a.shards,c));print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.factorized-relation-atlas.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
