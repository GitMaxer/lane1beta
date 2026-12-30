#!/usr/bin/env python3
import argparse,gzip,json,numpy as np
from pathlib import Path
from temporal_bridge_benchmark import records,assess,summary,canonical,EPOCHS
from transition_bridge import Bridge,digest,NIN,NOUT,WIDTH,DOSE
SEEDS=(6271,6323)
MODES=('adaptive','frozen_after_A','shared_dense','fixed','deranged')
def radial(m,dose):
 old=m.matrix();n=float(np.linalg.norm(old));
 if dose==0:return 0.
 if n<=dose:raise RuntimeError(('radial infeasible',n,dose))
 m.val*=1-dose/n
 v=float(np.linalg.norm(m.matrix()-old));assert abs(v-dose)<1e-12;return v

def run(seed,rows,order,emit):
 models={k:Bridge('adaptive' if k in ('adaptive','frozen_after_A','deranged')else'fixed',seed+100)for k in MODES}
 # shared dense full rank (support common to all eight output rows),
 # same initial zero and deterministic first 10-coordinate axis set.
 rng=np.random.default_rng(seed+100);common=rng.choice(NIN,WIDTH,replace=False);models['shared_dense'].support[:]=common
 x=np.array([r['x']for r in rows]);y=np.array([r['y']for r in rows]);rng=np.random.default_rng(seed+800+order[0]);prior={};out=[]
 # Common, FIT-phase-A-only initial residual statistic, no writer exposure.
 init=np.array([i for i,r in enumerate(rows)if r['split']=='fit'and r['domain']==order[0]]);init_corr=y[init].T@x[init];new=np.argsort(np.sum(np.abs(init_corr),axis=0))[-WIDTH:];models['shared_dense'].support[:]=new
 emit(dict(kind='initial_support',seed=seed,order=order,source_ids=[rows[i]['id']for i in init],shared_support=new.tolist(),shared_stats_sha=digest(init_corr),common_diagnostic_multiplications=len(init)*NOUT*NIN,operator_norms={k:float(np.linalg.norm(m.matrix()))for k,m in models.items()}))
 for ph,d in enumerate(order):
  ids=np.array([i for i,r in enumerate(rows)if r['split']=='fit'and r['domain']==d]);deranged=dict(zip(ids,np.roll(ids,1)))
  for epoch in range(EPOCHS):
   for i in rng.permutation(ids):
    for k,m in models.items():
     j=deranged[i]if k=='deranged'else i;norm,h,sup=m.update(x[i],y[j]);emit(dict(kind='write',seed=seed,order=order,mode=k,phase=ph,epoch=epoch,source=rows[i]['id'],target_source=rows[j]['id'],dose=norm,operator_sha=h,support_sha=sup))
   structural={};pre={k:m.matrix().copy()for k,m in models.items()}
   for k,m in models.items():
    z=m.adapt(k in ('adaptive','deranged')or(k=='frozen_after_A'and ph==0));changes=z['changes']
    structural[k]=dict(dose=float(np.linalg.norm(m.matrix()-pre[k])),changes=changes)
   matched=max(v['dose']for v in structural.values())
   # Match path-length budget rather than net displacement: topology movement
   # then target-blind radial contraction. Every step logged separately.
   for k,m in models.items():
    extra=radial(m,matched-structural[k]['dose']);emit(dict(kind='structure',seed=seed,order=order,mode=k,phase=ph,epoch=epoch,**structural[k],radial_dose=extra,matched_total=matched,operator_sha=digest(m.matrix()),support_sha=digest(m.support)))
  for k,m in models.items():
   pred=assess(m,rows);mat=m.matrix();ret=None
   if k in prior:
    old,oldmat=prior[k];b={r['id']:r for r in old if r['domain']==order[0]};a={r['id']:r for r in pred if r['domain']==order[0]};ret=dict(old_correct=sum(r['joint']for r in b.values()),old_retained=sum(r['joint']and a[i]['joint']for i,r in b.items()),old_lost=[i for i,r in b.items()if r['joint']and not a[i]['joint']],old_edges=int(np.count_nonzero(oldmat)),old_edges_survive=int(np.count_nonzero((oldmat!=0)&(mat!=0))),old_edge_sign_retained=int(np.count_nonzero(oldmat*mat>0)))
   q=dict(kind='panel',seed=seed,order=order,mode=k,phase=ph,summary=summary(pred),retention=ret,predictions=pred,operator=mat.tolist(),support=m.support.tolist(),rank=int(np.linalg.matrix_rank(mat)),parameter_count=80,inference_multiply_count=80,fit_correlation_diagnostic_multiplies=m.total_ops)
   emit(q);out.append({i:j for i,j in q.items()if i not in ('predictions','operator','support')});prior[k]=(pred,mat.copy())
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 writefile=gzip.GzipFile(filename='',mode='wb',fileobj=(out/'receipts.jsonl.gz').open('wb'),mtime=0)
 def emit(r):writefile.write((canonical(r)+'\n').encode())
 results=[]
 for seed in SEEDS:
  rows=records(seed);(out/f'sources_{seed}.json').write_text(canonical(rows)+'\n')
  for order in ((0,1),(1,0)):results.extend(run(seed,rows,order,emit))
 writefile.close();(out/'summary.json').write_text(canonical(results)+'\n')
if __name__=='__main__':main()
