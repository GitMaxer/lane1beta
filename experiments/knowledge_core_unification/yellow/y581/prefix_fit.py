"""Actual shared-first two-token FIT witness and sparse full-vocab margins."""
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified,conflict_bound
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y466.capture import observe,norm_delta
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from ziwago.organism.trainer_handoff import data_sha256
MARGIN=.02;MAX_ROUNDS=3

def gather(core,docs,evidence,scope):
 for c,rd,meta in docs:
  rr=rd['rows'];wanted=tuple(core.encode_text(c['answer']));assert len(wanted)==2 and rr and rr[0]['position']==0 and rr[0]['id']==c['id']
  q=qualified(rr,wanted,eos=core.eos_token_id);obs=q['observations']
  if not obs or (c['phase']=='A' and not q['completed']):return False
  for v in obs:
   k=(scope,c['id'],v['position'],v['x']['sha'],v['target']);e=dict(scope=scope,case_id=c['id'],phase=c['phase'],position=v['position'],source_pin=meta['source_pin'],target=v['target'],x=v['x'],acquired_score_sha=v['scores_sha'],actual_selected=v['actual_selected'],actual_prefix=v['actual_prefix'],earned=v['earned'],corrective=v['corrective'],earned_eos=v['earned_eos'],corrective_eos=v['corrective_eos'])
   evidence.setdefault(k,e)
 return True

def arrays(evidence):
 rows=list(evidence.values());return np.stack([unpack(z['x']).reshape(-1) for z in rows]),np.asarray([z['target'] for z in rows],dtype='i8')

def margins(W,evidence):
 X,y=arrays(evidence);out=[]
 for r,t in zip(X,y,strict=True):
  sc=torch.from_numpy(r.copy()).to(W)@W;own=float(sc[t]);sc[t]=-torch.inf;out.append(own-float(sc.max()))
 return out

def docs(core,session,rd,cases):
 from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
 from experiments.knowledge_core_unification.yellow.y466.capture import key
 return [(c,dict(rows=[z for z in rd['rows'] if z['id']==c['id']]),dict(source_pin=QualifiedPacket.issue(session['memory'],key(c['source'])).packet.source_pin)) for c in cases]

def base_fit(core,session,A,B,fits,result,save,seed):
 old=fits[:2];cap=norm_delta(B,A);result['lexical_base_cap']=cap;ev={};result['lexical_base_rounds']=[];r=result['fit']['B_prior']
 if not gather(core,docs(core,session,result['A_original_baseline'],old),ev,'historical_A_lexical_base') or not gather(core,docs(core,session,r,fits),ev,'current_B_rest_lexical_base'):
  result['base_refused']='actual_old_full_prefix_or_new_first_refusal';return None
 if r['report']['completed_correct']==4 and min(margins(A,ev))>=MARGIN:
  result['lexical_base_seal']=dict(status='baseline_ceiling_no_update',norm=0,min_margin=min(margins(A,ev)),D_sha=data_sha256(A));result['lexical_base_evidence']=list(ev.values());result['fit']['D_committed']=r;save();return A
 for i in range(MAX_ROUNDS):
  X,Y=arrays(ev);bound=conflict_bound(A.numpy(),X,Y.tolist(),MARGIN);z=dict(round=i,evidence_count=len(ev),bound=bound);result['lexical_base_rounds'].append(z);save()
  if bound['exact_conflicts']:result['base_refused']='exact_prefix_collision';break
  sol=solve(A.numpy(),X,Y,cap=cap,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed+i);z['solver']={k:v for k,v in vars(sol).items() if k!='candidate'};save()
  if sol.status!='fit_only_candidate':result['base_refused']=sol.reason;break
  D=A.clone();cols=list(sol.columns)
  if cols:D[:,cols]=torch.from_numpy(sol.candidate.copy())
  n=norm_delta(D,A);minm=min(margins(D,ev));z.update(columns=cols,candidate_sha=data_sha256(D),candidate_columns_bytes=packed(D[:,cols].contiguous()),norm=n,min_margin=minm)
  if n>cap+1e-8 or minm<MARGIN:result['base_refused']='lexical_base_represented_margin_or_cap';break
  set_projector(core,D);r=observe(core,fits,True,result['transport']);z['read']=r;n0=len(ev);ok=gather(core,docs(core,session,r,fits),ev,'current_B_rest_lexical_base');z['new_rows']=len(ev)-n0;z['post_margin']=min(margins(D,ev));z['all_complete']=r['report']['completed_correct']==4;result['lexical_base_evidence']=list(ev.values());save()
  if ok and z['all_complete'] and z['post_margin']>=MARGIN:
   result['lexical_base_seal']=dict(status='fit_only_D',round=i,norm=n,min_margin=z['post_margin'],D_sha=data_sha256(D));result['fit']['D_committed']=r;save();return D
  if not ok:result['base_refused']='old_complete_or_actual_next_row_refused';break
  if len(ev)==n0:result['base_refused']='no_new_actual_prefix_rows';break
 result.setdefault('base_refused','max3_lexical_base_rounds');result['lexical_base_evidence']=list(ev.values());return None
