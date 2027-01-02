"""GEO35 context-conditioned positive lexical residual diagonals and local revision."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import (WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical,make_inventory,verify_disjoint,rank_stats)
from .benchmark_lexical_phase_rotor import pairs
from .lexical_context_diagonal import (RIDGES,SHRINK,TEMPS,CONTEXT,CONTROLS,fit_stats,make_book,weights,score_delta,retained_bytes)

SEEDS=(350901,350907,350913,350921,350927,350933)

def inventory_eval(inv):
    t=time.perf_counter();d2=(inv.queries[:,None]-inv.candidates)**2;ms=(time.perf_counter()-t)*1e3
    return dict(inv=inv,delta2=d2,prepare_ms=ms,scratch_bytes=d2.nbytes)

def config(mode,K):
    if mode=='raw':return [(1.,.5,.2,0)]
    if mode=='global':return [(l,.5,.2,0)for l in RIDGES]
    if mode in ('hard','wrong_hard','static_pool','static_min'):return [(l,a,.2,0)for l in RIDGES for a in SHRINK]
    if mode=='static_best':return [(l,a,.2,j)for l in RIDGES for a in SHRINK for j in range(K)]
    return [(l,a,t,0)for l in RIDGES for a in SHRINK for t in TEMPS]

def score(book,data,mode,pars):
    inv=data['inv'];l,a,t,j=pars
    if mode=='raw':return np.einsum('nd,nkd->nk',inv.queries,inv.candidates),None
    w,g=weights(book,inv.queries,mode,l,a,t,j)
    return score_delta(data['delta2'],w,mode),g

def calibrate(book,calsets,modes):
    selected={};rows={}
    for mode in modes:
        options=[]
        for p in config(mode,len(book.groups)):
            stats=[]
            for c in calsets:
                s,_=score(book,c,mode,p);stats.append(rank_stats(s,c['inv']))
            options.append(dict(pars=p,macro_mrr=float(np.mean([v['macro_mrr']for v in stats])),by_relation=stats))
        best=max(options,key=lambda o:o['macro_mrr']);selected[mode]=best['pars']
        rows[mode]=dict(pars=list(best['pars']),cal_mean_mrr=best['macro_mrr'],cal=best['by_relation'],numeric_bytes=retained_bytes(book,mode),
           all_cal=[dict(pars=list(o['pars']),macro_mrr=o['macro_mrr'])for o in options])
    return selected,rows

def gate_summary(g,inv,groups):
    if g is None:return None
    d=np.argmax(g,axis=1);entropy=-np.sum(np.where(g>0,g*np.log(np.maximum(g,1e-300)),0.),axis=1)
    return dict(mean_entropy=float(np.mean(entropy)),mean_support=float(np.mean(np.sum(g>0,axis=1))),dominant_counts={str(int(k)):int(np.sum(d==i))for i,k in enumerate(groups)},
        held_categories={str(int(k)):{str(int(j)):int(np.sum((inv.groups==k)&(d==i)))for i,j in enumerate(groups)}for k in np.unique(inv.groups)})

def read_held(book,heldsets,selected,rows):
    for mode,p in selected.items():
        out=[]
        for h in heldsets:
            ms=[]
            for _ in range(3):
                t=time.perf_counter();s,g=score(book,h,mode,p);ms.append((time.perf_counter()-t)*1e3)
            out.append(dict(ranks=rank_stats(s,h['inv']),score_ms=float(np.median(ms)),delta_prepare_ms=h['prepare_ms']if mode!='raw'else 0.,
              candidate_scratch_bytes=h['scratch_bytes']if mode!='raw'else 0,gate=gate_summary(g,h['inv'],book.groups),decoded_book_bytes=book.decode()[0].nbytes+book.decode()[1].nbytes if mode!='raw'else 0))
        rows[mode]['held']=out

def compare(rows,a,b):
    ca,cb=rows[a],rows[b];out={}
    for sp in ('cal','held'):
        x=ca[sp]if sp=='cal'else [r['ranks']for r in ca[sp]]
        y=cb[sp]if sp=='cal'else [r['ranks']for r in cb[sp]]
        gains=[u['macro_mrr']-v['macro_mrr']for u,v in zip(x,y)]
        wins=[sum(u['per_group'][g]['mrr']>v['per_group'][g]['mrr']for g in v['per_group'])for u,v in zip(x,y)]
        out[sp]=dict(gain=float(np.mean(gains)),by_relation_gains=gains,category_wins=wins,pass_gate=bool(np.mean(gains)>=.01 and all(z>=2 for z in wins)))
    out['joint']=out['cal']['pass_gate']and out['held']['pass_gate']
    return out

def fit_books(stats,calsets):
    compact,err=make_book(stats,True);exact,_=make_book(stats,False)
    t=time.perf_counter();sel,rows=calibrate(compact,calsets,CONTEXT+CONTROLS);compact_ms=(time.perf_counter()-t)*1e3
    t=time.perf_counter();esel,erows=calibrate(exact,calsets,CONTEXT);exact_ms=(time.perf_counter()-t)*1e3
    chosen=max(CONTEXT,key=lambda n:rows[n]['cal_mean_mrr']);ctrl=max(CONTROLS,key=lambda n:rows[n]['cal_mean_mrr']);ex=max(CONTEXT,key=lambda n:erows[n]['cal_mean_mrr'])
    return dict(compact=compact,exact=exact,quant_error=err,selected=sel,rows=rows,exact_selected=esel,exact_rows=erows,chosen=chosen,control=ctrl,exact_chosen=ex,
      cal_ms=compact_ms,exact_cal_ms=exact_ms)

def finish_books(f,heldsets):
    cb,eb=f['compact'],f['exact'];read_held(cb,heldsets,f['selected'],f['rows']);read_held(eb,heldsets,f['exact_selected'],f['exact_rows'])
    # Same frozen compact configuration on exact book: quantization audit only.
    chosen=f['chosen'];p=f['selected'][chosen];audit=[]
    for h in heldsets:
        cq,cg=score(cb,h,chosen,p);eq,eg=score(eb,h,chosen,p)
        audit.append(dict(exact_same_config=rank_stats(eq,h['inv']),compact_same_config=rank_stats(cq,h['inv']),
            max_score_difference=float(np.max(abs(cq-eq))),mean_score_difference=float(np.mean(abs(cq-eq))),
            dominant_gate_agreement=float(np.mean(np.argmax(cg,axis=1)==np.argmax(eg,axis=1)))))
    return dict(compact_sha=cb.digest,exact_sha=eb.digest,book_bytes=cb.nbytes,exact_book_bytes=eb.nbytes,quant_error=f['quant_error'],local_counts=None,
        selected=f['selected'],rows=f['rows'],exact_rows=f['exact_rows'],chosen=chosen,control=f['control'],exact_chosen=f['exact_chosen'],
        gate=compare(f['rows'],chosen,f['control']),quantization_audit=audit,calibration_ms=f['cal_ms'],exact_calibration_ms=f['exact_cal_ms'])

def ranks_vector(s,inv):
    positive=s[np.arange(len(s)),inv.positives];return 1+np.sum((s>=positive[:,None])&(np.arange(s.shape[1])[None,:]!=inv.positives[:,None]),axis=1)

def rank_subset(s,inv,mask):
    rank=ranks_vector(s,inv);mask=np.asarray(mask,bool)
    if not mask.any():return dict(n=0,macro_mrr=None,top1=0)
    vals=[np.mean(1/rank[mask&(inv.groups==k)])for k in np.unique(inv.groups[mask])]
    return dict(n=int(mask.sum()),macro_mrr=float(np.mean(vals)),top1=int(np.sum(rank[mask]==1)))

def prepare_revision(x,y,g,cal,seed,rel_index):
    keys,counts=np.unique(g,return_counts=True);j=int(keys[np.lexsort((keys,-counts))[0]])
    ix=np.flatnonzero(g==j);rng=np.random.default_rng(seed+j*1009+rel_index*1237);z=rng.permutation(ix);new=z[len(z)//2:];initial=np.ones(len(g),bool);initial[new]=False
    st=fit_stats(x[initial],y[initial],g[initial]);full=fit_stats(x,y,g)
    base,_=make_book(st,True);rebuilt,_=make_book(full,True)
    sel,rows=calibrate(base,[cal],CONTEXT+('global',))
    idx=int(np.flatnonzero(full[3]==j)[0]);updated=base.revise(j,full[1][idx])
    loc_other=base.groups!=j
    if not np.array_equal(base.local[loc_other],updated.local[loc_other])or not np.array_equal(base.base,updated.base)or not np.array_equal(base.centroids,updated.centroids)or not np.array_equal(base.scales,updated.scales):raise AssertionError('unrelated chart bytes changed')
    return dict(base=base,updated=updated,rebuilt=rebuilt,selected=sel,rows=rows,group=j,initial_count=len(ix)-len(new),new_count=len(new),codes_changed=int(np.sum(base.local[idx]!=updated.local[idx])))

def finish_revision(rev,h):
    base,updated,rebuilt=rev['base'],rev['updated'],rev['rebuilt'];inv=h['inv'];j=int(np.flatnonzero(base.groups==rev['group'])[0]);out={}
    for mode in CONTEXT:
        p=rev['selected'][mode];s,g=score(base,h,mode,p);v,g2=score(updated,h,mode,p)
        if not np.array_equal(g,g2):raise AssertionError('frozen centroid gate changed')
        protected=g[:,j]==0;changed=np.any(s!=v,axis=1)
        if not np.array_equal(s[protected],v[protected]):raise AssertionError('protected source query changed')
        out[mode]=dict(pars=list(p),initial_cal=rev['rows'][mode]['cal'][0],protected_count=int(protected.sum()),affected_count=int((~protected).sum()),
            protected_score_pairs=int(np.sum(protected)*s.shape[1]),protected_changed=int(np.sum(changed&protected)),affected_changed=int(np.sum(changed&~protected)),
            protected_before=rank_subset(s,inv,protected),protected_after=rank_subset(v,inv,protected),
            affected_before=rank_subset(s,inv,~protected),affected_after=rank_subset(v,inv,~protected),
            all_before=rank_stats(s,inv),all_after=rank_stats(v,inv),gate=gate_summary(g,inv,base.groups))
    p=rev['selected']['global'];s,_=score(base,h,'global',p);v,_=score(rebuilt,h,'global',p)
    global_control=dict(pars=list(p),changed_queries=int(np.sum(np.any(s!=v,axis=1))),before=rank_stats(s,inv),after=rank_stats(v,inv))
    return dict(revised_fit_group=rev['group'],initial_direct_pairs=rev['initial_count'],new_direct_pairs=rev['new_count'],changed_ratio_code_bytes=rev['codes_changed'],
        initial_sha=base.digest,updated_sha=updated.digest,other_charts_exact=True,modes=out,global_recompute=global_control)

def panel(invs,known,seed):
    start=time.perf_counter();fits=[];cals=[];helds=[];stats=[];positive=[];revs=[]
    for i,(fit,cal,held)in enumerate(invs):
        verify_disjoint(fit,cal,held);x,y,g=pairs(fit,known);positive.append((x,y,g))
        st=fit_stats(x,y,g);stats.append(st);c=inventory_eval(cal);cals.append(c)
        fits.append(fit_books(st,[c]));revs.append(prepare_revision(x,y,g,c,seed,i))
    x=np.concatenate([v[0]for v in positive]);y=np.concatenate([v[1]for v in positive]);g=np.concatenate([v[2]for v in positive]);sub=np.concatenate([np.full(len(v[0]),i)for i,v in enumerate(positive)])
    joint_stat=fit_stats(x,y,g,sub);shared=fit_books(joint_stat,cals)
    # All relation-specific/shared/revision CAL choices frozen. No held list
    # prepared until now. Query gates use lexical values, never held category.
    for _,_,h in invs:helds.append(inventory_eval(h))
    result=[];revision=[]
    for i,f in enumerate(fits):
        v=finish_books(f,[helds[i]]);v['local_counts']=stats[i][4];result.append(v);revision.append(finish_revision(revs[i],helds[i]))
    s=finish_books(shared,helds);s['local_counts']=joint_stat[4]
    records=[]
    for i,(fit,cal,held)in enumerate(invs):
        records.append(dict(relation=fit.relation,fit_source_sha=fit.sha,cal_source_sha=cal.sha,held_source_sha=held.sha,
            fit_count=len(fit.queries),cal_count=len(cal.queries),held_count=len(held.queries),fit_entities=len(fit.entity_ids),cal_entities=len(cal.entity_ids),held_entities=len(held.entity_ids),
            fit_groups=sorted(set(map(int,fit.groups))),cal_groups=sorted(set(map(int,cal.groups))),held_groups=sorted(set(map(int,held.groups))),
            relation_specific=result[i],revision=revision[i]))
    return dict(seed=seed,relations=records,shared=s,wall_seconds=time.perf_counter()-start)

def run(path,out,panel_index=None,resume=False):
    nodes,edges,names=load_archive(path);eligible=[(a,b,r)for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];known=set(eligible)
    ids=sorted({x for a,b,r in eligible for x in (a,b)});t=time.perf_counter();features={i:lexical(nodes[i])for i in ids}
    print('source',len(nodes),len(edges),len(eligible),len(ids),'features seconds',time.perf_counter()-t,flush=True)
    panels=[]
    if resume:
        old=json.loads(out.read_text());panels=old['panels']
        if old['archive']!=WN_ARCHIVE or old['member']!=WN_NOUN:raise ValueError('source changed')
    keys={p['seed']for p in panels}
    for i,seed in enumerate(SEEDS):
        if (panel_index is not None and i!=panel_index)or seed in keys:continue
        order=np.random.default_rng(seed).permutation(GROUPS)
        invs=[tuple(make_inventory(nodes,eligible,features,gg,rel,seed,240)for gg in (order[:5],order[5:8],order[8:]))for rel in RELATIONS]
        v=panel(invs,known,seed);panels.append(v)
        obj=dict(archive=WN_ARCHIVE,member=WN_NOUN,nodes=len(nodes),direct_pointers=len(edges),eligible_pointers=len(eligible),feature_entities=len(ids),
                 names={str(g):names[g]for g in GROUPS},source='WordNet 3.0 Copyright 2006 Princeton University, NLTK corpus redistribution; dataset not copied',panels=panels)
        tmp=out.with_name(out.name+'.tmp');tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));tmp.replace(out)
        print(seed,[(r['relation'],r['relation_specific']['chosen'],r['relation_specific']['control'],r['relation_specific']['gate'])for r in v['relations']],v['shared']['gate'],v['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--wordnet',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args();run(args.wordnet,args.out,args.panel,args.resume)
