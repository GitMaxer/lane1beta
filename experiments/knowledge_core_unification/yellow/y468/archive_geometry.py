"""Read only Y465 historical committed FIT and current prior FIT rows.
No held arms, no source-answer lookup. Geometry/rank evidence only; full
projector and C stock cap absent, so no numerical budget feasibility claim.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np


def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).copy().reshape(v['shape']).astype('f8')

def rank(a):
 s=np.linalg.svd(a,compute_uv=False);return (int(np.sum(s>s[0]*1.e-12)) if len(s) else 0,tuple(map(float,s)))

def run(path):
 x=json.loads(path.read_text());hist=x['stages'][1]['fit_candidate'];cur=x['stages'][2]['fit_prior'];assert hist['fit'] and cur['fit'] and hist['rollback_exact'] and cur['rollback_exact']
 old_report={r['case_id']:r for r in hist['report']['rows']};current_report={r['case_id']:r for r in cur['report']['rows']};hrows=hist['rows'];crow=cur['rows'];old_first={r['id']:r for r in hrows if r['position']==0};old_eos={r['id']:r for r in hrows if r['position']==1};first={r['id']:r for r in crow if r['position']==0};terminal={r['id']:r for r in crow if r['position']==1}
 for k in old_first:
  assert old_report[k]['completed_correct'] and old_report[k]['learned_eos'] and old_first[k]['event'] and old_eos[k]['event'] and old_eos[k]['selected']==50256 and old_first[k]['selected']!=50256
 H=np.stack([unpack(r['x']) for r in hrows]);_,s,q=np.linalg.svd(H,full_matrices=False);rh=int(np.sum(s>s[0]*1.e-12));Q=q[:rh];F=np.stack([unpack(r['x']) for r in first.values()]);Z=F-(F@Q.T)@Q
 all_eventful=all(r['event'] and r['native_eventful'] for r in first.values());known=[];prospective=[];missing_first=[];missing_eos=[];wrong_prefix=[];comparisons=[];old_current=[]
 for i,(k,r) in enumerate(first.items()):
  if not (r['event'] and r['native_eventful']):missing_first.append(k);continue
  f=F[i];pre=old_first.get(k);teacher=pre['selected'] if pre else None
  if teacher is not None:
   old_current.append(f);known.append(f);h=unpack(pre['x']);comparisons.append(dict(id=k,expected_old_token=teacher,current_selected=r['selected'],historical_row_sha=pre['x']['sha'],current_row_sha=r['x']['sha'],row_distance=float(np.linalg.norm(f-h)),row_cos=float(f@h/(np.linalg.norm(f)*np.linalg.norm(h))),historical_protected_null_norm=float(np.linalg.norm(Z[i]))))
  else:prospective.append(f)
  if teacher is not None and r['selected']==teacher and k in terminal and terminal[k]['event'] and terminal[k]['native_eventful']:
   # Actual correct prefix earns next EOS target. Historical old EOS from
   # previous committed successful trajectory already protected as margin.
   known.append(unpack(terminal[k]['x']))
  else:
   missing_eos.append(k)
   if k in terminal:wrong_prefix.append(k)
 ranks=dict(historical=rank(H)[0],current_first=rank(F)[0],historical_plus_current_first=rank(np.vstack((H,F)))[0],projected_current_first=rank(Z)[0]);known_matrix=np.vstack([H]+[r[None] for r in known]);prospective_matrix=np.vstack([known_matrix]+[r[None] for r in prospective]);ranks.update(known_teacher_history_current=rank(known_matrix)[0],known_teacher_rows=len(known_matrix),prospective_including_unlabeled_new_first=rank(prospective_matrix)[0],prospective_rows=len(prospective_matrix))
 pairs=[]
 for (i,(a,ar)),(j,(b,br)) in combinations(enumerate(first.items()),2):
  if a.rsplit('-fit',1)[0]!=b.rsplit('-fit',1)[0]:pairs.append((a,b,float(np.linalg.norm(F[i]-F[j]))))
 return dict(seed=x['seed'],scope='historical committed successful FIT and current physical FIT prior projector only; no held data or teacher lookup',archive_sha=sha256(path.read_bytes()).hexdigest(),all_current_first_eventful=all_eventful,missing_current_first=missing_first,zero_event_first_count=sum(not r['event'] for r in first.values()),missing_current_earned_eos=missing_eos,wrong_or_unqualified_prefix_terminal_excluded=wrong_prefix,ranks=ranks,historical_singular=list(map(float,s)),projected_current_first_norms=np.linalg.norm(Z,axis=1).tolist(),projected_current_first_singular=list(rank(Z)[1]),min_cross_source_current_first_distance=min((z[2] for z in pairs),default=None),exact_cross_source_pairs=[z[:2] for z in pairs if z[2]==0],old_current_comparisons=comparisons,known_old_current_correct=sum(current_report[k]['completed_correct'] for k in old_first),budget_status='not computable: full current committed projector and exact C stock update cap absent',disposition='no_observation_refusal' if not all_eventful else 'geometry_available_no_budget_certificate')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();rows=[run(f) for f in a.inputs];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(json.dumps(rows,indent=2))
