"""Strong equal-budget direct typed relation means, FIT-actor CV selected."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from collections import defaultdict
import numpy as np
from .benchmark_relation_orientation import normalization,arrays,pair_indices,weighted_metrics,LAMBDAS
from .relation_orientation import fit_relation,fit_budget_pair,direction_cosine,qualify_context_pairs
from .benchmark_wisdm_interspace import weights
from .prepare_chain_shards import file_hash

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def target(name):
        p=root/meta[name+'_target'];assert file_hash(p)==meta[name+'_sha']
        with np.load(p,allow_pickle=False)as f:assert np.array_equal(f['ids'],s[name+'_ids']);return f['y']
    X=s['fit_x'];Y=target('fit');g=s['fit_g'];a=s['fit_a'];seed=meta['seed']+(0 if meta['source']=='phone'else 100003);rng=np.random.default_rng(seed);folds=np.array_split(rng.permutation(sorted(set(g))),4)
    start=perf_counter();loss={l:[]for l in LAMBDAS};fold_data=[]
    for f in folds:
        v=np.isin(g,f);norm=normalization(X[~v],Y[~v],g[~v]);tr=arrays(X[~v],Y[~v],g[~v],a[~v],norm);va=arrays(X[v],Y[v],g[v],a[v],norm);vx1,vx2,vy1,vy2,vg,vc=va;w=weights(vg);direct={}
        tx1,tx2,ty1,ty2,tg,tc=tr;T=ty2-ty1
        for key in sorted(set(tc)):
            m=np.asarray([v==key for v in tc]);direct[key]=weights(tg[m])@T[m]
        fold_data.append((tr,va,direct))
        for l in LAMBDAS:
            m=fit_relation('global',*tr,l,seed=seed);p=m.predict(vx1,vx2,vc);loss[l].append(float(w@np.mean((p-(vy2-vy1))**2,axis=1)))
    l=min(LAMBDAS,key=lambda l:(np.mean(loss[l]),l));gains=defaultdict(list)
    for tr,va,direct in fold_data:
        vx1,vx2,vy1,vy2,vg,vc=va;T=vy2-vy1;m=fit_relation('global',*tr,l,seed=seed);p=m.predict(vx1,vx2,vc);err=np.mean((p-T)**2,axis=1)
        for i,k in enumerate(vc):
            if k in direct:gains[k].append(float(err[i]-np.mean((direct[k]-T[i])**2)))
    score={k:float(np.mean(v))for k,v in gains.items()};cvms=1000*(perf_counter()-start);norm=normalization(X,Y,g);tr=arrays(X,Y,g,a,norm);global_model=fit_relation('global',*tr,l,seed=seed);d=X.shape[1];budget=4*d*d*8+4*d*8+8;t=perf_counter();m=fit_budget_pair(*tr,global_model,score,budget=budget,min_groups=min(8,len(set(g))));fitms=1000*(perf_counter()-t)
    def src(name):
        xx=s[name+'_x'];gg=s[name+'_g'];aa=s[name+'_a'];i,j,G,ctx=pair_indices(gg,aa);xx=(xx-norm[0])/norm[1];return xx[i],xx[j],G,ctx,i,j
    c1,c2,cg,cc,ci,cj=src('cal');h1,h2,hg,hc,hi,hj=src('held');start=perf_counter();cp=m.predict(c1,c2,cc);hp=m.predict(h1,h2,hc);ms=1000*(perf_counter()-start);rev=m.predict(h2,h1,tuple((b,a)for a,b in hc));assert np.array_equal(hp,-rev)
    keys={(a,b)for a,b,_,_ in m.pair_origins};unknown=np.asarray([v not in keys for v in hc]);assert np.array_equal(hp[unknown],global_model.predict(h1,h2,hc)[unknown])
    commit=sha256(cp.tobytes()+hp.tobytes()).hexdigest();CY=target('cal');HY=target('held');CY=(CY-norm[2])/norm[3];HY=(HY-norm[2])/norm[3];cy=CY[cj]-CY[ci];hy=HY[hj]-HY[hi];co,valid=direction_cosine(cp,cy);good=valid&(co>=np.sqrt(.5));q=qualify_context_pairs(cc,good,cg,accuracy=.8,min_groups=8);calmask=np.asarray([v in q for v in cc]);cm=weighted_metrics(cp,cy,cg,calmask)
    known=set(meta['known']);masks={'known_pair':np.asarray([a in known and b in known for a,b in hc]),'mixed_pair':np.asarray([(a in known)!=(b in known) for a,b in hc]),'new_pair':np.asarray([a not in known and b not in known for a,b in hc])};rows=[]
    for scope,mask in masks.items():
        w=weighted_metrics(hp[mask],hy[mask],hg[mask]);sel=np.asarray([v in q for v in hc])[mask];diag=weighted_metrics(hp[mask],hy[mask],hg[mask],sel);wg=weights(hg[mask]);mass=float(wg[sel].sum());order=np.argsort(-np.linalg.norm(hp[mask],axis=1),kind='stable');n=min(len(order),int(np.searchsorted(np.cumsum(wg[order]),mass))+1)if mass>0 else 0;matched=np.zeros(len(order),bool);matched[order[:n]]=True;balanced=weighted_metrics(hp[mask],hy[mask],hg[mask],matched)
        rows.append(dict(seed=meta['seed'],source=meta['source'],scope=scope,arm='budget_pair',held=w,cal=weighted_metrics(cp,cy,cg),typed_cal=cm,typed_held=diag,matched_norm=balanced,qualified_context_pairs=len(q),model_bytes=m.model_bytes,budget_bytes=budget,selected_pairs=len(keys),selected_pair_coverage=int((mask&~unknown).sum()),fit_cv_ms=cvms,fit_ms=fitms,read_cal_held_ms=ms,ridge=l,execution_permitted=False))
    return dict(seed=meta['seed'],source=meta['source'],prediction_commitment=commit,selected=tuple((a,b,score[a,b])for a,b in sorted(keys)),rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());cases=[case(a.shards,c)for c in m['cases']]
    print(json.dumps(dict(version='goa.budget-relation-pair.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
