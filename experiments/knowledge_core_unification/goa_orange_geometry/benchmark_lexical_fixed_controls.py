"""Post-primary equal-width zero-training diagnostic; no promotion."""
from pathlib import Path
import argparse,json,time
import numpy as np
from .benchmark_lexical_relation_geometry import load_archive,lexical,make_inventory,verify_disjoint,eval_model,WN_ARCHIVE,WN_NOUN,GROUPS
from .lexical_relation_geometry import LexicalMetric,_init_projection,INPUT_DIM


def run(path,results_path):
    d=json.loads(results_path.read_text())
    if d['archive_sha256']!=WN_ARCHIVE or d['noun_member_sha256']!=WN_NOUN or d['quick']:raise ValueError('different source/protocol')
    nodes,edges,_=load_archive(path);eligible=[(a,b,r) for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];ids=sorted({x for a,b,r in eligible for x in (a,b)});features={i:lexical(nodes[i]) for i in ids};rows=[]
    for p in d['panels']:
        t=time.perf_counter();seed=p['seed'];r=p['relation'];width=p['width'];fit,cal,held=[make_inventory(nodes,eligible,features,p[k+'_groups'],r,seed,240) for k in ('fit','cal','held')];verify_disjoint(fit,cal,held)
        if [x.sha for x in (fit,cal,held)]!=[p[k+'_source_sha256'] for k in ('fit','cal','held')]:raise ValueError('inventory replay mismatch')
        start=time.perf_counter();random=_init_projection(fit.queries,width,seed);random_ms=1000*(time.perf_counter()-start)
        start=time.perf_counter();f=np.concatenate([fit.queries,fit.candidates.reshape(-1,INPUT_DIM)],axis=0);_,vec=np.linalg.eigh(f.T@f);pca=np.ascontiguousarray(vec[:,-width:]*np.sqrt(INPUT_DIM/width));pca_ms=1000*(time.perf_counter()-start)
        rr={}
        for name,w,setup_ms in (('random',random,random_ms),('pca',pca,pca_ms)):
            for mode in ('euclidean_full','euclidean_chord'):
                m=LexicalMetric(mode,w,np.zeros(width),fit.sha);cs,cm=eval_model(m,cal);hs,hm=eval_model(m,held);rr[name+'_'+mode]=dict(cal=cs,held=hs,held_ms=hm,cal_ms=cm,setup_ms=setup_ms,state_sha256=m.state_digest,numeric_bytes=m.retained_numeric_bytes)
        s=max(rr,key=lambda k:rr[k]['cal']['macro_mrr']);rows.append(dict(seed=seed,relation=r,width=width,fit_sha256=fit.sha,cal_sha256=cal.sha,held_sha256=held.sha,fixed_cal_selected=s,trained_cal_selected=p['guarded_selected'],trained_cal_mrr=p['rows'][p['guarded_selected']]['cal']['macro_mrr'],trained_held=p['rows'][p['guarded_selected']]['held'],rows=rr))
        print(f'{seed} {r} {width} {time.perf_counter()-t:.1f}s',flush=True)
    summary={}
    for relation,width in sorted({(x['relation'],x['width']) for x in rows}):
        rr=[x for x in rows if (x['relation'],x['width'])==(relation,width)];summary[f'{relation}/{width}D']=dict(panels=len(rr),fixed_held_mrr=float(np.mean([x['rows'][x['fixed_cal_selected']]['held']['macro_mrr'] for x in rr])),trained_held_mrr=float(np.mean([x['trained_held']['macro_mrr'] for x in rr])),fixed_held_wins=sum(x['rows'][x['fixed_cal_selected']]['held']['macro_mrr']>x['trained_held']['macro_mrr'] for x in rr),fixed_held_top1=sum(x['rows'][x['fixed_cal_selected']]['held']['top1'] for x in rr),trained_held_top1=sum(x['trained_held']['top1'] for x in rr),count=sum(x['trained_held']['count'] for x in rr),numeric_bytes=rr[0]['rows'][rr[0]['fixed_cal_selected']]['numeric_bytes'],arms={k:float(np.mean([p['rows'][k]['held']['macro_mrr'] for p in rr])) for k in rr[0]['rows']})
    return dict(scope='Post-primary fixed projection diagnostic, no promotion, identical FIT/CAL/HELD lists and stored dimensions; source lexical cues retained, no HKB authority/native claim.',source=WN_ARCHIVE,panels=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO10_FIXED_CONTROL_RESULTS.json'));a=p.parse_args();d=run(a.wordnet,a.results);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
