"""Wave18H — exact same source+phase owner read-path localization.
No corrective W write. Capture actual projected SLL reads, teacher/full-score
rank, and final W evidence. Use known native teacher only for measuring loss;
free generator receives no target and uses full registered vocabulary.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np
from . import native_repair
from ..blue_wave17_content_credit.audit import observing

def run(seed,assets,out,trace):
    old=native_repair.ARMS;native_repair.ARMS=('baseline',)
    try:
        with observing(trace):native_repair.run(seed,assets,out)
    finally:native_repair.ARMS=old

def analyze(native,trace):
    x=json.loads(native.read_text());rows=[json.loads(s)for s in trace.read_text().splitlines()];teacher=[];free=[];wave=None;source=[];idx=0;prompt=None
    for r in rows:
        k=r['kind']
        if k=='train_begin':
            wave=r['wave'];source=[];idx=0
            for p in r['pairs']:source.extend([(tuple(p['stimulus']),p['response'][0],True),(tuple(p['stimulus']),p['response'][0],False)])
            probe=r['probe_tokens']
        elif k=='teacher':
            q,t,phase=source[idx];idx+=1;assert r['onset']==phase;teacher.append(dict(r,group=q,content=t))
        elif k=='train_end':assert idx==len(source)
        elif k=='free_begin':prompt=r['prompt']
        elif k=='free':free.append(r)
    onset=[r for r in teacher if r['onset']and r['eventful']];stop=[r for r in teacher if not r['onset']and r['eventful']]
    # Final weights observed from final actual native teacher update.
    W=np.asarray(teacher[-1]['w_after'],float);labels=[int(t)for t in probe[:-1]]
    post=free[-sum(len(r['raw_decisions'])for r in x['arms']['baseline']['post']['rows']):]
    reads=[r for r in post if r['pos']==0];assert len(reads)==18
    cases={r['prompt']:r for r in x['cases']};word_to_id=dict(zip(('copper','marble','velvet'),labels));P=np.stack([r['read']for r in reads]);Y=np.asarray([word_to_id[cases[r['prompt']]['answer']]for r in reads])
    scores=P@W.T;label_i=np.asarray([labels.index(i)for i in Y]);rank=[r['score']['probe'][str(y)]['rank']for r,y in zip(reads,Y)]
    winner=np.asarray([r['score']['winner']for r in reads]);margin=scores[np.arange(len(P)),label_i]-np.max(np.where(np.eye(4,dtype=bool)[label_i],-np.inf,scores),axis=1)
    def pair_geom(A,Y):
        a,b=np.triu_indices(len(A),1);D=np.linalg.norm(A[a]-A[b],axis=1);same=Y[a]==Y[b]
        return dict(within_median=float(np.median(D[same])),between_median=float(np.median(D[~same])),exact_collisions_between=int(np.count_nonzero(D[~same]==0)),pair_count=int(len(D)))
    B=np.asarray([r['read']for r in onset if r['wave']==3]);T=np.asarray([r['content']for r in onset if r['wave']==3])
    final_teacher=B@W.T;ti=np.asarray([labels.index(t)for t in T]);tm=final_teacher[np.arange(len(B)),ti]-np.max(np.where(np.eye(4,dtype=bool)[ti],-np.inf,final_teacher),axis=1)
    # No fitted classifier installation. Train-only nearest read prototypes as
    # a detached diagnostic for available physical class information.
    observed=[t for t in labels if np.any(T==t)];centroid=np.stack([B[T==t].mean(0) for t in observed]);nearest=np.asarray(observed)[np.argmin(np.sum((P[:,None,:]-centroid[None,:,:])**2,axis=-1),axis=1)];covered=np.isin(Y,observed)
    return dict(seed=x['seed'],native_result=x['arms']['baseline']['post']['completed_correct'],actual_teacher_onset=len(onset),actual_teacher_stop=len(stop),last_wave_teacher_correct=int(np.count_nonzero(tm>0)),last_wave_teacher_total=len(tm),last_wave_teacher_margins=tm.tolist(),native_free_class_ranks=rank,free_margin=margin.tolist(),free_winner_histogram=dict(collections.Counter(map(str,winner.tolist()))),raw_reads_geometry=pair_geom(np.array([r['q']for r in reads]),Y),decoder_reads_geometry=pair_geom(P,Y),teacher_reads_geometry=pair_geom(B,T),detached_teacher_prototype_correct=int(np.count_nonzero((nearest==Y)&covered)),detached_teacher_prototype_total=int(covered.sum()),teacher_class_coverage={str(t):int(np.count_nonzero(T==t))for t in labels},all_classes_teacher_observed=len(observed)==len(labels),max_score_closure=max(r['closure']for r in teacher+free),actual_ticks=x['total_actual_ticks'],post_rows=[dict(prompt=r['prompt'],target=int(y),winner=int(w),rank=int(z),margin=float(m))for r,y,w,z,m in zip(reads,Y,winner,rank,margin)],writes=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.trace);r=analyze(a.out,a.trace);a.summary.write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k not in ('post_rows','last_wave_teacher_margins','free_margin','native_free_class_ranks')})
