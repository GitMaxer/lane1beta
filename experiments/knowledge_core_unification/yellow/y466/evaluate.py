"""Reload sealed same native B-rest and apply FIT-only multi-row projector solver.
Actual training-wording first rows and causally earned next EOS rows only;
no held wording used before final candidate seal. Native full decoder untouched.
"""
import argparse,json,dataclasses,gc
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import arr,set_projector
from experiments.knowledge_core_unification.yellow.y450.protect import basis,errors
from ziwago.organism.trainer_handoff import data_sha256
from .capture import fixture,make_core,route,observe,norm_delta,key
from experiments.knowledge_core_unification.yellow.y464.append_chart import append,requalify,encoder_pin
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y459.multi_margin import solve
MARGIN=.02;GUARD=2e-6;OLD_TOL=2e-6

def clean(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,tuple):return [clean(v) for v in x]
 if isinstance(x,list):return [clean(v) for v in x]
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 return x

def materialize(A,B,X,Z,y,eventful,earned):
 cap=norm_delta(B,A);before=data_sha256(A);r=solve(A.numpy(),X,Z,np.asarray(y,dtype=np.int64),eventful=eventful,earned_eos=earned,margin=MARGIN,guard=GUARD,cap=cap,scope='fit_only')
 assert data_sha256(A)==before
 info={f.name:clean(getattr(r,f.name)) for f in dataclasses.fields(r) if f.name not in ('candidate_columns','delta_columns')};info['exact_cap']=cap
 if r.status!='fit_only_candidate':return None,info
 cols=list(r.columns);D=A.clone()
 if cols:
  candidate=np.asarray(r.candidate_columns);assert candidate.shape==(A.shape[0],len(cols)) and candidate.dtype==np.float32;D[:,cols]=torch.from_numpy(candidate.copy())
 actual=norm_delta(D,A);old=errors(X,A,D);margins=[];winners=[]
 for x,t in zip(Z,y,strict=True):
  scores=torch.as_tensor(x,dtype=torch.float32)@D;other=scores.clone();other[t]=-torch.inf;margins.append(float(scores[t]-other.max()));winners.append(int(scores.argmax()))
 info.update(actual_norm=actual,actual_old_fit_logits=old,actual_fit_margins=margins,actual_fit_winners=winners,candidate_sha=data_sha256(D))
 if actual>cap+1e-7 or old['max_logit_drift']>OLD_TOL or old['old_winners']!=old['new_winners'] or min(margins)<MARGIN-1e-6 or winners!=list(y):info['native_materialization']='refused';return None,info
 info['native_materialization']='admitted_fit_candidate';return D,info

def matched_sham(A,D,cols,X,seed):
 if not cols:return None,dict(status='no_nonzero_update')
 delta=(D[:,cols].double()-A[:,cols].double());u,s,v=torch.linalg.svd(delta,full_matrices=False);rank=int((s>s[0]*1e-12).sum());U,_=basis(X);rng=np.random.default_rng(seed+7411);q=torch.from_numpy(rng.normal(size=(A.shape[0],rank)));q-=U@(U.T@q);R,_=torch.linalg.qr(q,mode='reduced');assert R.shape[1]==rank;new=(R*s[:rank])@v[:rank];S=A.clone();S[:,cols]=(A[:,cols].double()+new).float();target=norm_delta(D,A);norm=norm_delta(S,A);scale=target/norm if norm else 0.;S[:,cols]=(A[:,cols].double()+scale*(S[:,cols].double()-A[:,cols].double())).float();old=errors(X,A,S);n=norm_delta(S,A)
 meta=dict(status='matched_sham',rank=rank,target_norm=target,represented_norm=n,active_columns=cols,old_fit_logits=old,gram_error=float((new.T@new-delta.T@delta).abs().max()),candidate_sha=data_sha256(S))
 if abs(n-target)>1e-6 or old['max_logit_drift']>OLD_TOL or old['old_winners']!=old['new_winners']:meta['status']='refused_sham_precision';return None,meta
 return S,meta

def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();capdoc=json.loads(a.capture.read_text());seed=capdoc['seed'];arm=capdoc['arm'];body,m,states,sources,fits,held=fixture(seed);assert {v['id'] for v in sources}=={v['id'] for v in capdoc['sources']};core,lex,chart=make_core(seed,a.assets,m,sources);assert chart.map_sha==capdoc['initial_chart_sha'] and m.generation==capdoc['initial_generation']
 Bname=sources[1]['id'];record(body,'obs-'+Bname,Bname,states[Bname]);m2=m.refresh();chart2=append(requalify(chart,core,lex,m2),core,lex,m2,key(Bname));assert chart2.map_sha==capdoc['chart_sha'] and m2.generation==capdoc['memory_generation'];session=dict(chart=chart2,memory=m2,reserved=[s['id'] for s in sources]);assert chart2.entries[0].code64==chart.entries[0].code64
 result=dict(seed=seed,arm=arm,capture_sha=data_sha256(capdoc),chart_sha=chart2.map_sha,memory_generation=m2.generation,partition_sha=chart2.partition.digest,sources=sources,fits=fits,held=held,status='running',transport=[],fit={},solves=[],arms={},scope='exact B-rest reload; actual training wording FIT only; no held candidate selection; full native greedy natural EOS')
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(a.capture.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(a.capture.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B,P=pair['A'],pair['B'],pair['P'];assert data_sha256(A)==capdoc['A_sha'] and data_sha256(B)==capdoc['B_sha'] and list(loop.token_ids)==pair['token_ids']==list(range(50257)) and loop.architecture_id==pair['architecture'];assert data_sha256(loop.w_projector)==data_sha256(B) and encoder_pin(core)==capdoc['initial_encoder_pin']
  bpin=state_hash(core);assert bpin==capdoc['B_rest_sha'] and tuple(capdoc['B_clock'])==clocks(core) and capdoc['B_rng_sha']==rng_pin();result['B_rest_sha']=bpin;result['reload_exact']=True;save()
  with route(core,lex,session,result['transport']):
   D=None;cols=[];X=None;solver_rows=[]
   if capdoc['status']=='ready_fit_solver':
    X=np.stack([arr(r['x']) for r in capdoc['old_rows']]);Z=np.stack([arr(r['x']) for r in capdoc['new_rows']]);targets=[r['teacher_token'] for r in capdoc['new_rows']];assert all(core.encode_text(next(c['answer'] for c in fits if c['id']==r['id']))[0]==t for r,t in zip(capdoc['new_rows'],targets,strict=True));new_rows=capdoc['new_rows'];solver_rows=[dict(id=r['id'],position=0,x=r['x'],target=t,eventful=True,earned_eos=False) for r,t in zip(new_rows,targets,strict=True)]
    D,info=materialize(A,B,X,Z,targets,[True]*len(Z),[False]*len(Z));result['solves'].append(dict(rows=solver_rows,**info));save();print(seed,arm,'SOLVE1',info['status'],info.get('reason'),info.get('lower_norm'),info.get('actual_norm'),flush=True)
    if D is not None:
     cols=info['columns'];set_projector(core,D);nf=observe(core,fits,True,result['transport']);result['fit']['direct_content']=nf;save();newids={r['id'] for r in new_rows};rn=[r for r in nf['report']['rows'] if r['case_id'] in newids];result['direct_status']='new_fit_complete' if len(rn)==2 and all(r['completed_correct'] for r in rn) else 'direct_content_fit_incomplete'
     if not all(r['completed_correct'] for r in rn):
      # Both actual intended FIT prefixes and both actual next eventful rows.
      eos_rows=[];prefix_ok=True
      for original,t in zip(new_rows,targets,strict=True):
       rr=[r for r in nf['rows'] if r['id']==original['id']];r0=next((r for r in rr if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in rr if r['position']==1 and r['event'] and r['native_eventful']),None)
       if r0 is None or r0['selected']!=t or r0['x']['sha']!=original['x']['sha'] or r1 is None:prefix_ok=False;break
       eos_rows.append(dict(id=original['id'],position=1,x=r1['x'],target=core.eos_token_id,eventful=True,earned_eos=True,actual_prefix=t))
      if prefix_ok and len(eos_rows)==2:
       rows2=solver_rows+eos_rows;Z2=np.stack([arr(r['x']) for r in rows2]);E,i2=materialize(A,B,X,Z2,[r['target'] for r in rows2],[r['eventful'] for r in rows2],[r['earned_eos'] for r in rows2]);result['solves'].append(dict(rows=rows2,**i2));save();print(seed,arm,'SOLVE2',i2['status'],i2.get('reason'),i2.get('lower_norm'),flush=True)
       if E is not None:
        D=E;cols=i2['columns'];set_projector(core,D);ef=observe(core,fits,True,result['transport']);result['fit']['direct_joint']=ef;result['direct_status']='new_fit_complete' if all(r['completed_correct'] for r in ef['report']['rows'] if r['case_id'] in newids) else 'joint_fit_incomplete';save()
       else:result['direct_status']='joint_eos_refused'
      else:result['direct_status']='no_complete_actual_intended_prefix_pair_for_eos'
    else:result['direct_status']='first_fit_solver_refused'
   else:result['direct_status']='capture_fit_gate_refused'
   S=None
   if D is not None and cols:
    S,meta=matched_sham(A,D,cols,X,seed);result['direct_sham']=meta
   result['seal']=dict(fit_only=True,held_candidates_not_tuned=True,direct_sha=None if D is None else data_sha256(D),sham_sha=None if S is None else data_sha256(S),P_sha=None if P is None else data_sha256(P));save()
   candidates=[('B_native',B),('A_projector',A)]+([('protected_P',P)] if P is not None else [])+([('direct_margin',D)] if D is not None else [])+([('direct_sham',S)] if S is not None else [])
   for name,W in candidates:
    r=set_projector(core,W);res=observe(core,held,False,result['transport']);entry=dict(set=r,update_norm=norm_delta(W,A),**res)
    if X is not None:entry['fit_logits']=errors(X,A,W)
    result['arms'][name]=entry;save();print(seed,arm,name,[(r['observed_output'],r['completed_correct']) for r in res['report']['rows']],flush=True)
   set_projector(core,B);assert state_hash(core)==bpin;result['status']='complete';save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':main()
