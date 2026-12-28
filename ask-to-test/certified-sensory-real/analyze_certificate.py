"""NumPy independent FP64 cosine, actual certificate/decision checks, and exact-dot counts."""
import argparse,collections,gzip,json,statistics
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
with (gzip.open(a.input,'rt')if str(a.input).endswith('.gz')else open(a.input))as f:rs=[json.loads(l)for l in f]
owners={(r['seed'],r['width'],r['preprocess']):r for r in rs if r['stage']=='owner'}
stats={};timing={};worst_slack=float('inf');max_cos_error=0.;max_bound_error=0.;bound_checks=0;identical=0;full_reads=0;index_bytes={}
def count(key):return stats.setdefault('/'.join(map(str,key)),collections.Counter())
for r in rs:
 if r['stage']!='read':continue
 k=(r['seed'],r['width'],r['preprocess']);o=owners[k];A=np.array(o['transformed_anchor_vectors'],dtype=np.float64);A/=np.linalg.norm(A,axis=1,keepdims=True)
 eids=o['actual_eids'];n=len(eids);query=np.array(r['query_vectors'],dtype=np.float64);query/=np.linalg.norm(query,axis=1,keepdims=True)
 full=r['arms']['full']['rows'];assert len(full)==len(r['indices'])==len(query)
 full_reads+=len(full)
 for j,(idx,v,f) in enumerate(zip(r['indices'],query,full)):
  score=A@v;rank=sorted(zip(eids,score),key=lambda p:(-p[1],p[0]));actual=f['ranks']['raw_scan_only']
  # Exact sorting can differ only at true FP64 ties; assert source actual top and scores.
  assert set(x[0]for x in actual)==set(eids)
  score_map=dict(rank);error=max(abs(sc-score_map[eid])for eid,sc in actual);max_cos_error=max(max_cos_error,error);assert error<=2e-15
  # Use native exact scores for exact ties; independent scores verify all distances.
  assert all(actual[i][1]>=actual[i+1][1] for i in range(len(actual)-1))
  best,runner=actual[0],actual[1];decision=best[0]if best[1]>=.75 and best[1]>runner[1] and best[1]-runner[1]>=.2 else None
  assert decision==f['chosen_eid']
  for arm,frac in [('half',.5),('three_quarters',.75)]:
   z=r['arms'][arm]['rows'][j];c=z['certificate'];coords=c['coords'];remaining=sorted(set(range(A.shape[1]))-set(coords));rnk=int(A.shape[1]*frac)
   assert rnk==c['rank']==len(coords) and c['width']==A.shape[1]
   variance=np.mean(A*A,axis=0)-np.mean(A,axis=0)**2
   # Identical variance tie would be sorted by actual coordinate ID.
   assert coords==sorted(range(A.shape[1]),key=lambda j:(-variance[j],j))[:rnk]
   project=A[:,coords];quant=project.astype(np.float16).astype(np.float64);err=np.linalg.norm(project-quant,axis=1);res=np.linalg.norm(A[:,remaining],axis=1)
   ub=quant@v[coords]+err*np.linalg.norm(v[coords])+res*np.linalg.norm(v[remaining])+1e-9;upper=dict(c['upper_bounds'])
   e=max(abs(upper[eid]-ub[i])for i,eid in enumerate(eids));max_bound_error=max(max_bound_error,e);assert e<=2e-14
   slack=min(upper[eid]-sc for eid,sc in rank);worst_slack=min(worst_slack,slack);assert slack>=0
   exact=dict(c['evaluated_scores']);actual_map=dict(actual)
   assert all(abs(exact[eid]-actual_map[eid])<=2e-15 for eid in exact)
   assert not c['bound_violation'] and c['exact_evaluations']==len(exact)<=n and c['bound_evaluations']==n and c['eligible']==n
   assert c['index_bytes']==A.shape[1]*8+n*rnk*2+n*16
   assert (z['chosen_eid'],z['actual_output_sha256'],z['mismatch'],z['source'])==(decision,f['actual_output_sha256'],f['mismatch'],f['source'])
   index_bytes[(*k,arm)]=c['index_bytes'];identical+=1;bound_checks+=n
   for group in [('all',arm),(r['width'],r['preprocess'],r['view'],arm)]:
    q=count(group);q.update({'queries':1,'full_equivalent':n,'actual_exact':c['exact_evaluations'],'bound_calls':n,'zero_exact':int(c['exact_evaluations']==0),
      'known':int(idx<o['known_count']),'correct_known':int(idx<o['known_count']and decision==eids[idx]),'wrong_known':int(idx<o['known_count']and decision is not None and decision!=eids[idx]),'novel':int(idx>=o['known_count']),'novel_admitted':int(idx>=o['known_count']and decision is not None),f'reason:{c["reason"]}':1})
 for arm,v in r['arms'].items():
  z=timing.setdefault(arm,{'scope_seconds':0.,'read_seconds':0.});z['scope_seconds']+=v['scope_seconds'];z['read_seconds']+=v['read_seconds']
for v in stats.values():v['fraction_exact_saved']=1-v['actual_exact']/v['full_equivalent']
print(json.dumps({'status':rs[-1]['stage'],'actual_native_owners':len(owners),'actual_writes':sum(len(o['actual_writer'])for o in owners.values()),'native_full_reads':full_reads,'matched_certified_reads':identical,'bound_checks':bound_checks,'minimum_bound_slack':worst_slack,'max_cosine_error':max_cos_error,'max_bound_recompute_error':max_bound_error,'stats':stats,'index_bytes':{arm:sum(v for k,v in index_bytes.items()if k[-1]==arm)for arm in ('half','three_quarters')},'sample_timings':timing},indent=2))
