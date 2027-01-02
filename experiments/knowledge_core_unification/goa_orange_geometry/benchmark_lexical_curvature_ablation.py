"""Frozen GEO10 fixed-W scoring intervention; no post-fit optimization."""
from pathlib import Path
import argparse,json,time
import numpy as np
from .benchmark_lexical_relation_geometry import load_archive,lexical,make_inventory,verify_disjoint,eval_model,WN_ARCHIVE,WN_NOUN,GROUPS
from .lexical_relation_geometry import LexicalMetric,fit_metric


def orientation(model,inventory):
    p=inventory.candidates[np.arange(len(inventory.queries)),inventory.positives]
    f=model.score_list(inventory.queries,p[:,None,:])[:,0];r=model.score_list(p,inventory.queries[:,None,:])[:,0]
    return dict(count=len(f),forward_wins=int(np.sum(f>r)),reverse_wins=int(np.sum(f<r)),ties=int(np.sum(f==r)),median_forward_minus_reverse=float(np.median(f-r)))


def run(path,results_path):
    d=json.loads(results_path.read_text())
    if d['archive_sha256']!=WN_ARCHIVE or d['noun_member_sha256']!=WN_NOUN or d['quick']:raise ValueError('different source/protocol')
    nodes,edges,_=load_archive(path);eligible=[(a,b,r) for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];ids=sorted({x for a,b,r in eligible for x in (a,b)});features={i:lexical(nodes[i]) for i in ids};rows=[]
    for p in d['panels']:
        t=time.perf_counter();seed=p['seed'];r=p['relation'];width=p['width'];fit,cal,held=[make_inventory(nodes,eligible,features,p[k+'_groups'],r,seed,240) for k in ('fit','cal','held')];verify_disjoint(fit,cal,held)
        if [x.sha for x in (fit,cal,held)]!=[p[k+'_source_sha256'] for k in ('fit','cal','held')]:raise ValueError('inventory replay mismatch')
        cm=p['cal_geometry_selected'];em='euclidean_full';models={}
        for mode in (cm,em):
            model,_=fit_metric(fit.queries,fit.candidates,fit.positives,mode,width,fit.sha,seed=seed,lr=p['rows'][mode]['lr'],epochs=20)
            if model.state_digest!=p['rows'][mode]['state_sha256']:raise ValueError('FIT state replay mismatch')
            models[mode]=model
        cur=models[cm];euc=models[em];pairs=[('curved_fit_curved_score',cur),('curved_fit_flat_score',LexicalMetric(em,cur.projection,cur.query_bias,cur.fit_digest)),('flat_fit_flat_score',euc),('flat_fit_curved_score',LexicalMetric(cm,euc.projection,euc.query_bias,euc.fit_digest))]
        res={}
        for key,m in pairs:
            h,ms=eval_model(m,held);res[key]=dict(held=h,held_ms=ms,orientation=orientation(m,held),state_sha256=m.state_digest)
        rows.append(dict(seed=seed,relation=r,width=width,curved_mode=cm,fit_sha256=fit.sha,cal_sha256=cal.sha,held_sha256=held.sha,exact_fit_replays=2,rows=res))
        print(f'{seed} {r} {width} {time.perf_counter()-t:.1f}s',flush=True)
    summary={}
    for relation,width in sorted({(x['relation'],x['width']) for x in rows}):
        rr=[x for x in rows if (x['relation'],x['width'])==(relation,width)];summary[f'{relation}/{width}D']={}
        for a,b in (('curved_fit_curved_score','curved_fit_flat_score'),('flat_fit_curved_score','flat_fit_flat_score')):
            ds=[p['rows'][a]['held']['macro_mrr']-p['rows'][b]['held']['macro_mrr'] for p in rr]
            summary[f'{relation}/{width}D'][a+'_minus_'+b]=dict(delta=float(np.mean(ds)),wins=sum(v>0 for v in ds),panels=len(ds),panel_deltas=ds,curved_mean=float(np.mean([p['rows'][a]['held']['macro_mrr'] for p in rr])),flat_mean=float(np.mean([p['rows'][b]['held']['macro_mrr'] for p in rr])))
    return dict(scope='Fixed projection and query orientation; no retraining, exact replay of selected curved and euclidean-full FIT model, identical supplied HELD lists. Not native/HKB/causal population evidence.',source=WN_ARCHIVE,panels=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO10_CURVATURE_ABLATION_RESULTS.json'));a=p.parse_args();d=run(a.wordnet,a.results);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
