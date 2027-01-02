"""G138 paid complete mixed inventory calibration, unchanged G135 model."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_phase_residual import prepare,filehash,weight,standard,endpoint_hash
from .benchmark_contrastive_wisdm import select_model,select_mrr,inventories,REGS
from .benchmark_wisdm_candidate_set import assess
from .contrastive_affine_euclidean import affine_dataset,fit_affine_euclidean
from .contrastive_orientation import dataset,fit_contrastive
from .candidate_set_calibration import fit_candidate_set,apply_candidate_set
from .inventory_rank_calibration import fit_inventory_rank,apply_inventory_rank
from .complete_group_budget import select_complete_groups
from .benchmark_wisdm_phase_residual import CACHE_SHA,OUTER_SHA,INNER_SHA
SEEDS=(27601,27603,27607,27609,27611,27613)

def balanced(rows):
    groups={}
    for r in rows:
        x=np.asarray(r.distances);truth=r.candidates.index(r.observed);rank=int((x<=x[truth]).sum());groups.setdefault(r.group,[]).append((1./rank,float(rank==1)))
    v=np.asarray([np.mean(z,axis=0)for z in groups.values()])
    return dict(actor_balanced_mrr=float(v[:,0].mean()),actor_balanced_top1=float(v[:,1].mean()))

def select_directed(X,Y,g,U,V,sg,source,target,fitY,maxiter):
    if maxiter==96:return select_model(X,Y,g,U,V,sg,'cross_diagonal',source,target,fitY=fitY)
    prepared=dataset(X,fitY,g,'cross_diagonal');opts=[];t=time.perf_counter()
    for reg in REGS:
        m=fit_contrastive(X,fitY,g,mode='cross_diagonal',source_view=source,target_view=target,reg=reg,_prepared=prepared,maxiter=maxiter)
        fn=lambda x,y,m=m:m.score(x,y,source_view=source,target_view=target)
        opts.append((select_mrr(fn,U,V,sg),reg,m,fn))
    best=max(opts,key=lambda z:(z[0],z[1]));return best[2],best[3],best[0],(time.perf_counter()-t)*1000

def run(root,meta,raw_rows,maxiter=96):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);xm,xs=standard(S['fit_x'],w);Ty=target('fit');ym,ys=standard(Ty,w)
    X={k:(S[k+'_x']-xm)/xs for k in ('fit','sel','cal','held')};Y={'fit':(Ty-ym)/ys,'sel':(target('sel')-ym)/ys}
    source,target_view=meta['source'],meta['target'];D=X['fit'].shape[1]
    m,fn,sel,ms=select_directed(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,source,target_view,Y['fit'],96)
    Y['cal']=(target('cal')-ym)/ys;Y['held']=(target('held')-ym)/ys
    allc=np.ones(len(Y['cal']),bool);known=np.isin(S['held_a'],meta['known']);allh=np.ones(len(known),bool)
    C,cm,cc,csha=inventories(fn,X['cal'],Y['cal'],S['cal_g'],allc,allc,meta['seed'],'cal')
    # Full mixed CAL only, never inspect HELD cache rows. Source-only
    # selection operates before target arrays are materialized or scored.
    actors=set(map(int,S['cal_g']))
    rr=sorted([row for row in raw_rows if row['person']in actors],key=lambda z:(z['person'],z['activity']))
    XC=np.asarray([np.mean(row[source+'_invariant'],axis=0)for row in rr])
    gc=np.asarray([row['person']for row in rr],dtype=np.int64);ac=np.asarray([row['activity']for row in rr])
    k=np.isin(ac,meta['known'])
    assert np.array_equal(gc[k],S['cal_g']) and np.array_equal(ac[k],S['cal_a']) and np.array_equal(XC[k],S['cal_x'])
    full_source=(XC-xm)/xs;budget=len(C)
    plans={mode:select_complete_groups(full_source,gc,budget=budget,method=mode)for mode in ('smallest','farthest')}
    Yraw=np.asarray([np.mean(row[target_view+'_invariant'],axis=0)for row in rr])
    assert np.array_equal(Yraw[k],target('cal'))
    YC=(Yraw-ym)/ys
    inventories_by={'known_original':(C,cc,cm,tuple(sorted(actors)),len(C),len(C))}
    for label,mask in [('mixed_full',np.ones(len(gc),bool)),*((mode,np.isin(gc,plan.actor_groups))for mode,plan in plans.items())]:
        records,ms,comps,sha=inventories(fn,full_source,YC,gc,mask,mask,meta['seed'],'mixed-cal-'+label)
        inventories_by[label]=(records,comps,ms,tuple(sorted(set(map(int,gc[mask])))),len(records),len(gc))
    rows=[]
    for scope,mask in (('known',known),('unseen',~known),('mixed',allh)):
        H,hm,hc,hsha=inventories(fn,X['held'],Y['held'],S['held_g'],mask,mask,meta['seed'],scope)
        for label,(records,cmp,calms,groups,labels,source_rows)in inventories_by.items():
            for policy in ('rank','normalized_gap','fractional_guard'):
                t=time.perf_counter();cal=fit_inventory_rank(records)if policy=='fractional_guard'else fit_candidate_set(records,mode=policy);calfit_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter();seen={};sizes=[];n=[];hits=0;refused=0;full=0
                for z in H:
                    v=apply_inventory_rank(cal,candidates=z.candidates,distances=z.distances)if policy=='fractional_guard'else apply_candidate_set(cal,candidates=z.candidates,distances=z.distances)
                    good=z.observed in v.candidates;seen[z.group]=seen.get(z.group,True)and good
                    hits+=int(good);sizes.append(len(v.candidates));n.append(len(z.candidates));full+=len(v.candidates)==len(z.candidates)
                    refused+=v.status in ('unqualified_inventory_full_set','insufficient_groups_full_set')
                rows.append(dict(scope=scope,arm=label,policy=policy,queries=len(H),groups=len(seen),groups_covered=sum(seen.values()),rows_covered=hits,
                    chosen_candidates=sum(sizes),total_candidates=sum(n),full_sets=full,refused=refused,cal_groups=len(groups),cal_actor_ids=groups,cal_labels=labels,
                    source_rows_considered=source_rows,cal_comparisons=cmp,cal_score_ms=calms,cal_fit_ms=calfit_ms,cal_threshold=cal.threshold,
                    cal_sizes=getattr(cal,'observed_sizes',()),cal_identity=cal.identity_sha,held_sha=hsha,score_ms=hm,policy_ms=(time.perf_counter()-t)*1000))
    return dict(seed=meta['seed'],source=source,model_parameters=m.coefficients,model_bytes=m.model_bytes,known_budget=budget,full_mixed_labels=len(gc),rows=rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path,required=True);a.add_argument('--shards',type=Path,required=True);a.add_argument('--seed',type=int,choices=SEEDS);a.add_argument('--maxiter',type=int,choices=(96,256),default=96);p=a.parse_args()
    raw=p.cache.read_bytes();assert sha256(raw.rstrip(b'\n')).hexdigest()==CACHE_SHA
    data=json.loads(raw);assert data['outer_sha']==OUTER_SHA and data['inner_sha']==INNER_SHA
    if p.seed is None:return
    manifest=json.loads((p.shards/'manifest.json').read_text());rows=[]
    for meta in manifest['cases']:
        if meta['seed']!=p.seed:continue
        rows.append(run(p.shards,meta,data['rows'],p.maxiter));print(meta['seed'],meta['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
