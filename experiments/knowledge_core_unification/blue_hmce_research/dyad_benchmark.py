#!/usr/bin/env python3
"""R4 frozen pair/path evaluation; all binding fitted to measured views, not teacher."""
from dyad_binding import *
import sys

def pairs(rows,ii,key):
    groups=defaultdict(list)
    for i in ii:groups[rows[i].gold[key]].append(i)
    p=[]
    for name,g in sorted(groups.items()):
        if len(g)==2:p.append(g)
        else:require(len(g)==1 and key=='paraphrase_pair','complete paired panels')
    return np.asarray(p,dtype=int).reshape(-1,2)

def run(seed,family,out):
    t=time.perf_counter();out.mkdir(parents=True,exist_ok=False)
    rows=World(seed,family).build();by_panel={p:np.array([i for i,r in enumerate(rows)if r.gold['split']==p],int)for p in PANELS}
    m=Binding(seed);snap=m.fit(*[[(rows[i].source,rows[i].base)for i in by_panel[p]]for p in ('fit','cal')]);pin=to_json(snap)
    (out/'binding_snapshot.json').write_text(pin+'\n')
    gold={k:np.array([r.gold[k]for r in rows])for k in TASKS};base=np.stack([r.base for r in rows])
    arrays={'base':base,**{'gold_'+k:v for k,v in gold.items()}};rec=[];results={};fit=by_panel['fit'];known=np.array([r.gold['all_known']for r in rows])
    for v in VARIANTS:
        typed=[];physical=[];routes=Counter()
        for i,r in enumerate(rows):
            x,z,k,route=m.encode(r.source,r.base,v,'typed64');y,z2,k2,route2=m.encode(r.source,r.base,v,'physical64');require(np.array_equal(z,z2)and k==k2 and route==route2 and k==known[i],'immutable typed/authority');typed.append(x);physical.append(y);routes[tuple(sorted(route.items()))]+=1
            rec.append(dict(source_id=r.source.source_id,variant=v,typed_sha=asha(x),physical_sha=asha(y),route=route,known=bool(k)))
        for space,X in [('typed64',np.stack(typed)),('physical64',np.stack(physical))]:
            key=space+'__'+v;arrays[key]=X;panels={};pred={}
            for task,n in TASKS.items():
                W=ridge_fit(X[fit],np.eye(n)[gold[task][fit]]);P=np.argmax(ridge_apply(X,W),axis=1);arrays[key+'__W__'+task]=W;arrays[key+'__pred__'+task]=P.astype(np.int16);pred[task]=P
            for panel,ii in by_panel.items():
                p={'n':len(ii),'known':int(np.sum(known[ii])),'pairs':{}}
                if panel!='held_unknown':p['tasks']={task:class_metrics(gold[task][ii],pred[task][ii],n)for task,n in TASKS.items()}
                for pair_key in ('role_pair','path_pair','paraphrase_pair'):
                    ij=pairs(rows,ii,pair_key)
                    if not len(ij):continue
                    a,b=X[ij[:,0]],X[ij[:,1]];d=np.linalg.norm(a.astype(float)-b.astype(float),axis=1)
                    entry={'n':len(ij),'exact':int(np.sum(np.all(a==b,axis=1))),'anchor_exact':int(np.sum(np.all(a[:,:20]==b[:,:20],axis=1))),'median_distance':float(np.median(d)),'mean_distance':float(np.mean(d)),'min_distance':float(np.min(d)),'max_distance':float(np.max(d))}
                    if panel!='held_unknown':
                        for name,tasks in [('role',('actor_id','receiver_id')),('path',('path_first','path_last','path_direction')),('joint',('actor_id','receiver_id','path_first','path_last','path_direction'))]:
                            ok=np.ones(len(ij),bool);inv=np.ones(len(ij),bool)
                            for task in tasks:ok&=np.all(pred[task][ij]==gold[task][ij],axis=1);inv&=pred[task][ij[:,0]]==pred[task][ij[:,1]]
                            entry[name+'_both_correct']=int(ok.sum());entry[name+'_prediction_invariant']=int(inv.sum())
                        for task in ('relation_additive','relation_modular','actor_color','receiver_color'):
                            mask=gold[task][ij[:,0]]!=gold[task][ij[:,1]]
                            entry[task+'_differing']=int(mask.sum());entry[task+'_differing_both_correct']=int((mask&np.all(pred[task][ij]==gold[task][ij],axis=1)).sum())
                    p['pairs'][pair_key]=entry
                panels[panel]=p
            results[key]={'panels':panels,'route_counts':[{'route':dict(k),'n':n}for k,n in routes.items()],'readout_params':sum(65*n for n in TASKS.values())}
    # Exact output controls evaluated after all variants, no tuning.
    def compare(u,v,ref):
        a,b,c=(arrays['typed64__'+k].astype(float)for k in (u,v,ref));dot1=np.sum(a*c,axis=1);dot2=np.sum(b*c,axis=1)
        return {'max_norm_difference':float(np.max(abs(np.linalg.norm(a,axis=1)-np.linalg.norm(b,axis=1)))),'max_fixed_dot_difference':float(np.max(abs(dot1-dot2))),'anchor_exact':int(np.sum(np.all(a[:,:20]==b[:,:20],axis=1)))}
    ctl=compare('learned_local','matched_sham','fixed_binding');z=arrays['typed64__learned_local'][:,m.perm]*m.sign;ctl['max_aligned_vector_error']=float(np.max(np.abs(z-arrays['typed64__aligned_permutation'])));ctl['aligned_prediction_exact_by_task']={k:int(np.sum(arrays['typed64__learned_local__pred__'+k]==arrays['typed64__aligned_permutation__pred__'+k]))for k in TASKS}
    dots=[]
    for v in VARIANTS[1:]:
        X=arrays['physical64__'+v].astype(float);Q=base.astype(float);cos=np.sum(X*Q,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Q,axis=1));dots.append(float(np.max(np.abs(np.arccos(np.clip(cos,-1,1))-ANGLE))))
    ctl['max_transport_angle_error']=max(dots);require(ctl['max_transport_angle_error']<1e-6,'matched physical angle')
    require(ctl['max_norm_difference']<1e-6 and ctl['max_fixed_dot_difference']<1e-6 and ctl['anchor_exact']==len(rows),'matched sham');require(ctl['max_aligned_vector_error']==0,'aligned signed permutation')
    require(to_json(m.snapshot())==pin,'model frozen through held eval')
    def src_records():
        for r in rows:
            d=dataclasses.asdict(r.source);d['raw']=r.source.raw.decode('utf-8');yield {'source':d,'source_sha':r.source.receipt_sha(),'base_sha':asha(r.base),'gold':r.gold}
    gzip_lines(out/'source_receipts.jsonl.gz',src_records());gzip_lines(out/'geometry_receipts.jsonl.gz',rec);np.savez_compressed(out/'vectors_weights_predictions.npz',**arrays)
    summary={'seed':seed,'family':family,'source_rows':len(rows),'panel_counts':dict(Counter(r.gold['split']for r in rows)),'geometry_receipts':len(rec),'actual_active_coefficients':snap['actual_active_coefficients'],'global_coefficients':snap['global_coefficients'],'local_extra_coefficients':snap['local_extra_coefficients'],'calibration':[{k:v for k,v in t.items()if k not in ('fit_sources','cal_sources')}for t in snap['qualification']],'controls':ctl,'results':results,'binding_source_sha256':sha(Path(__file__).with_name('dyad_binding.py').read_bytes()),'benchmark_source_sha256':sha(Path(__file__).read_bytes()),'elapsed_s':time.perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'claim_boundary':'detached synthetic source-observed binding, no native CA3/Cortex/Mesh/SLL, no actual inference of supplied roles or EOS'}
    (out/'report.json').write_text(to_json(summary)+'\n');print(seed,family,len(rows),'maps',snap['actual_active_coefficients'],'seconds',round(summary['elapsed_s'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);p.add_argument('--families',nargs='+',default=FAMILIES);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    for s in a.seeds:
        for f in a.families:run(s,f,a.out/f'{s}_{f}')
