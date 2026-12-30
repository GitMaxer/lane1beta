#!/usr/bin/env python3
"""R7 exact factor and CAL route benchmark, all fixed variants at equal angle."""
from radial_transport import *
from dyad_benchmark import pairs

def run(seed,family,out):
    t0=time.perf_counter();out.mkdir(parents=True,exist_ok=False);rows=FactorWorld(seed,family).build();by_panel={p:np.array([i for i,r in enumerate(rows)if r.gold['split']==p],int)for p in PANELS};fit=by_panel['fit']
    m=Radial(seed);snap=m.fit(*[[(rows[i].source,rows[i].base)for i in by_panel[p]]for p in ('fit','cal')]);pin=to_json(snap);(out/'binding_snapshot.json').write_text(pin+'\n')
    gold={k:np.array([r.gold[k]for r in rows])for k in TASKS};base=np.stack([r.base for r in rows]);arrays={'base':base,**{'gold_'+k:v for k,v in gold.items()}};rec=[];results={};known=np.array([r.gold['all_known']for r in rows]);charts=[m.charts(r.source,r.base)for r in rows]
    for v in VARIANTS:
        vectors=[];energies=defaultdict(list);err=[];normerr=[];orth=[];tnorm=[];abstain=0;projrole=[];projpath=[];radial=[];angular=[];routes=Counter()
        for i,r in enumerate(rows):
            x,t,z=m.allocate(r.source,r.base,v,charts[i]);vectors.append(x);qual=z['qualified'];routes[z['selected']]+=1;radial.append(z['radial_fraction']);angular.append(z['angular_fraction']);abstain+=int(not qual);err.append(abs(z['actual_angle']-z['requested_angle']));normerr.append(abs(z['norm']-1));orth.append(abs(z['dot_q_t']));tnorm.append(abs(z['tangent_norm']-float(z['requested_angle']>0 and qual)))
            for k,e in z['realized_tangent_energy'].items():energies[k].append(e)
            if z['role_preprojection_norm']is not None:projrole.append(z['role_preprojection_norm'])
            if z['path_preprojection_norm']is not None:projpath.append(z['path_preprojection_norm'])
            rec.append(dict(source_id=r.source.source_id,output_sha=asha(x),tangent_sha=asha(t),**z))
        X=np.stack(vectors);arrays[v]=X;panels={};pred={}
        for task,n in TASKS.items():
            W=ridge_fit(X[fit],np.eye(n)[gold[task][fit]]);P=np.argmax(ridge_apply(X,W),axis=1);arrays[v+'__W__'+task]=W;arrays[v+'__pred__'+task]=P.astype(np.int16);pred[task]=P
        for panel,ii in by_panel.items():
            p={'n':len(ii),'known':int(np.sum(known[ii])),'pairs':{}}
            if panel!='held_unknown':p['tasks']={task:class_metrics(gold[task][ii],pred[task][ii],n)for task,n in TASKS.items()}
            for pk in ('role_pair','path_pair','paraphrase_pair'):
                ij=pairs(rows,ii,pk)
                if not len(ij):continue
                a,b=X[ij[:,0]],X[ij[:,1]];d=np.linalg.norm(a.astype(float)-b.astype(float),axis=1);entry={'n':len(ij),'exact':int(np.sum(np.all(a==b,axis=1))),'median_distance':float(np.median(d))}
                if panel!='held_unknown':
                    for name,tasks in [('role',('actor_id','receiver_id')),('path',('path_first','path_last','path_direction')),('joint',('actor_id','receiver_id','path_first','path_last','path_direction'))]:
                        ok=np.ones(len(ij),bool);inv=np.ones(len(ij),bool)
                        for task in tasks:ok&=np.all(pred[task][ij]==gold[task][ij],axis=1);inv&=pred[task][ij[:,0]]==pred[task][ij[:,1]]
                        entry[name+'_both_correct']=int(ok.sum());entry[name+'_prediction_invariant']=int(inv.sum())
                    for task in ('relation_additive','relation_modular','actor_color','receiver_color'):
                        mask=gold[task][ij[:,0]]!=gold[task][ij[:,1]];entry[task+'_differing']=int(mask.sum());entry[task+'_differing_both_correct']=int((mask&np.all(pred[task][ij]==gold[task][ij],axis=1)).sum())
                p['pairs'][pk]=entry
            panels[panel]=p
        results[v]={'panels':panels,'readout_params':sum(65*n for n in TASKS.values()),'dose':dict(n=len(rows),abstain=abstain,max_angle_error=max(err),max_norm_error=max(normerr),max_orth_error=max(orth),max_tangent_norm_error=max(tnorm),tangent_channel_energies={k:{'min':min(x),'mean':float(np.mean(x)),'max':max(x)}for k,x in energies.items()},selected_routes=dict(routes),radial_fraction_mean=float(np.mean(radial)),angular_fraction_mean=float(np.mean(angular)),role_min_projected_norm=min(projrole)if projrole else None,path_min_projected_norm=min(projpath)if projpath else None)}
        require(max(err)<1e-6 and max(normerr)<1e-6,'dose/norm')
    require(to_json(m.snapshot())==pin,'immutable measurement model')
    def records():
        for r in rows:
            d=dataclasses.asdict(r.source);d['raw']=r.source.raw.decode();yield dict(source=d,source_sha=r.source.receipt_sha(),base_sha=asha(r.base),gold=r.gold)
    gzip_lines(out/'source_receipts.jsonl.gz',records());gzip_lines(out/'geometry_receipts.jsonl.gz',rec);np.savez_compressed(out/'vectors_weights_predictions.npz',**arrays)
    summary=dict(seed=seed,family=family,source_rows=len(rows),geometry_receipts=len(rec),actual_active_coefficients=snap['actual_active_coefficients'],adaptive_gate=m.gate(),calibration=[{k:v for k,v in t.items()if k not in ('fit_sources','cal_sources')}for t in snap['qualification']],results=results,elapsed_s=time.perf_counter()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,allocation_source_sha256=sha(Path(__file__).with_name('radial_transport.py').read_bytes()),benchmark_source_sha256=sha(Path(__file__).read_bytes()),claim_boundary='detached synthetic physical64 transport, no native ticks or measured energy')
    (out/'report.json').write_text(to_json(summary)+'\n');print(seed,family,len(rows),'seconds',round(summary['elapsed_s'],2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=SEEDS);p.add_argument('--families',nargs='+',default=FAMILIES);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    for s in a.seeds:
        for f in a.families:run(s,f,a.out/f'{s}_{f}')
