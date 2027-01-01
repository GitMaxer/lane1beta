"""Recompute Y630 actual A-only FIT repair; no prior weight or held reuse."""
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified,conflict_bound
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y466.capture import observe,norm_delta
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y443.state import _masked
from ziwago.organism.trainer_handoff import data_sha256
SEED=28487;MARGIN=.02

def repair_A(core,W0,A,orig,old,result,save,expected,prior):
 assert data_sha256(W0)==expected['prior_W0_sha'] and data_sha256(A)==expected['prior_A_sha'];assert [(z['id'],z['position'],z['x']['sha'],z['scores_sha']) for z in orig['rows']]==[(z['id'],z['position'],z['x']['sha'],z['scores_sha']) for z in prior['A_original_baseline']['rows']];assert orig['report']['completed_correct']==1
 cap=norm_delta(A,W0);assert cap==expected['stock_cap'];rest=state_hash(core);rp=rng_pin();bc=clocks(core);cp=data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),[('spiking_language_loop','w_projector')]));d=dict(W0_sha=data_sha256(W0),original_A_sha=data_sha256(A),original_A_rest_sha=rest,original_A_complement=cp,original_A_rng=rp,original_A_clock=bc,original_A_score_parity=True,original_stock_cap=cap,rounds=[]);result['A_repair']=d;ev={}
 def witness(r,W,scope):
  stats=[];ok=True
  for i,c in enumerate(old):
   rr=[z for z in r['rows'] if z['id']==c['id']]
   for z in rr:
    sc=torch.from_numpy(unpack(z['x']).copy()).to(W)@W;assert data_sha256(sc)==z['scores_sha'] and int(sc.argmax())==z['winner']
   q=qualified(rr,tuple(core.encode_text(c['answer'])));report=next(v for v in r['report']['rows'] if v['case_id']==c['id']);completed=q['completed'] and report['completed_correct'] and report['learned_eos'];stats.append(bool(completed));ok=ok and bool(q['observations']) and (i!=0 or completed)
   for v in q['observations']:ev.setdefault((c['id'],v['position'],v['x']['sha'],v['target']),dict(scope=scope,**v))
  return ok,all(stats)
 def arrays():return np.stack([unpack(z['x']).reshape(-1) for z in ev.values()]),np.asarray([z['target'] for z in ev.values()],dtype='i8')
 def margins(W):
  X,Y=arrays();out=[]
  for xx,y in zip(X,Y,strict=True):sc=torch.from_numpy(xx.copy()).to(W)@W;own=float(sc[y]);sc[y]=-torch.inf;out.append(own-float(sc.max()))
  return out
 ok,done=witness(orig,A,'original_A_FIT');assert ok and not done;save()
 for i in range(3):
  X,Y=arrays();bd=conflict_bound(W0.numpy(),X,Y.tolist(),MARGIN);r=dict(round=i,evidence_count=len(ev),bound=bd);d['rounds'].append(r);save()
  if bd['exact_conflicts']:d['refused']='exact_prefix_collision';break
  sol=solve(W0.numpy(),X,Y,cap=cap,qualified=True,margin=MARGIN,audit_mode='cached',seed=SEED+i);r['solver']={k:v for k,v in vars(sol).items() if k!='candidate'}
  if sol.status!='fit_only_candidate':d['refused']=sol.reason;break
  C=W0.clone();cols=list(sol.columns)
  if cols:C[:,cols]=torch.from_numpy(sol.candidate.copy())
  n=norm_delta(C,W0);mm=min(margins(C));r.update(columns=cols,candidate_sha=data_sha256(C),candidate_columns_bytes=packed(C[:,cols]),norm=n,min_margin=mm)
  if n>cap+1e-8 or mm<MARGIN:d['refused']='original_budget_or_margin';break
  receipt=set_projector(core,C);assert receipt['complement']==cp and clocks(core)==bc and rng_pin()==rp;r0=observe(core,old,True,result['transport']);r['read']=r0;n0=len(ev);ok,done=witness(r0,C,'A_repair_'+str(i));r.update(old_preserved=ok,all_complete=done,new_rows=len(ev)-n0,post_min_margin=min(margins(C)));d['evidence']=list(ev.values());set_projector(core,A);assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==bc;save();print(SEED,'A_repair',i,done,ok,r['post_min_margin'],flush=True)
  if not ok:d['refused']='original_correct_A_sequence_refused';break
  if done and r['post_min_margin']>=MARGIN:
   assert data_sha256(C)==expected['prior_C_sha'];set_projector(core,C);d['seal']=dict(fit_only=True,prior_C_exact=True,C_sha=data_sha256(C),norm=n,stock_cap=cap,min_margin=r['post_min_margin'],no_held_A=True);result['A_corrected_rest_sha']=state_hash(core);save();return C,r0
  if len(ev)==n0:d['refused']='no_new_actual_prefix';break
 d.setdefault('refused','bounded_A_repair_exhausted');set_projector(core,A);assert state_hash(core)==rest;return None,None
