"""Actual Y466 typed append replay + historical physical protected bridge.
Separate current support-assisted native speech comparisons, no default."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture,swap_values,validate
from experiments.knowledge_core_unification.yellow.y466.capture import make_core,route,observe,key,extend as chart_extend,refusal,norm_delta
from experiments.knowledge_core_unification.yellow.y466.evaluate import materialize
from experiments.knowledge_core_unification.yellow.y464.append_chart import start as chart_start,encoder_pin
from experiments.knowledge_core_unification.yellow.y495.append_bridge import start as bridge_start,extend as bridge_extend
from experiments.knowledge_core_unification.yellow.y497.typed_bridge import field_receipt
from experiments.knowledge_core_unification.yellow.y478.support_lane import SupportObservation
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import arr,set_projector
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y511.physical import codecs_for,anchor,prepare,map_info,history_read,enter,MODES,serial,JointRefusal
from .fit_stage import robust_fit,obtain_arm

def receipt_from(d):
 d=dict(d);d['values']=None if d['values'] is None else bytes.fromhex(d['values']);
 if 'positive' in d:d['positive']=tuple(tuple(v) for v in d['positive']);return SupportObservation(**d)
 d['eventful_ticks']=tuple(d['eventful_ticks']);return Receipt(**d)

def run(seed,assets,original_dir,out,horizon=8):
 body,m,states,sources,fits,held=fixture(seed);cap=None;ev=None
 core,lex,chart=make_core(seed,assets,m,sources);session=dict(chart=chart,memory=m,reserved=[s['id'] for s in sources]);ec=chart_start(core,lex,m);b0=bridge_start(ec,core,lex,m);bA,ma=bridge_extend(b0,chart,core,lex,m);result=dict(seed=seed,status='running',horizon=horizon,scope='fresh same-support typed append acquisition + FIT-only duration0/native measured8 invariant margin, actual earned-prefix EOS, original A cap; baseline and robust held controls only after seal',sources=sources,training=[],transport=[],fit={},cases=[],A_bridge=ma,A_bridge_sha=bA.identity,initial_chart_sha=chart.map_sha)
 def save():out.write_text(json.dumps(result,allow_nan=False))
 def teach(i):
  s=sources[i];t=clocks(core);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
  result['training'].append(dict(phase=s['phase'],ticks=clocks(core)[0]-t[0],encoder_pin=encoder_pin(core),chart_sha=session['chart'].map_sha));save();return core.spiking_language_loop.w_projector.detach().clone()
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);enc=encoder_pin(core)
  with route(core,lex,session,result['transport']):
   A=teach(0);assert encoder_pin(core)==enc
   if cap is not None:assert data_sha256(A)==cap['A_sha'] and chart.map_sha==cap['initial_chart_sha']
   af0=observe(core,[h for h in held if h['phase']=='A'] if cap is not None else fits[:2],cap is None,result['transport']);result['A_original_baseline']=af0;result['fresh_no_held_before_seal']=cap is None;save()
  qA=QualifiedPacket.issue(m,key(sources[0]['id']));protected,hist=history_read(core,lex,chart,bA,m,qA,horizon);result['historical_A']=hist;save();print(seed,'A_history',hist['status'],flush=True)
  pole=arr(result['transport'][-1]['stock_pole']);m2,c2,ext=chart_extend(core,lex,body,m,chart,states,sources,pole);session.update(chart=c2,memory=m2);result['extension']=ext
  qA2=QualifiedPacket.issue(m2,key(sources[0]['id']));qB2=QualifiedPacket.issue(m2,key(sources[1]['id']));u=qA2.packet.h().ravel();v=qB2.packet.h().ravel();assert np.array_equal(u>0,v>0) and np.max(abs(swap_values(u)-v))<1e-12 and np.max(abs(swap_values(v)-u))<1e-12
  result['same_support']=dict(positive=int((u>0).sum()),mask_sha=sha256((u>0).tobytes()).hexdigest(),field_l2=float(np.linalg.norm(u-v)),amplitude_swap_exact_max_error=float(np.max(abs(swap_values(u)-v))),source_pins=[qA2.packet.source_pin,qB2.packet.source_pin],field_sha=[qA2.packet.h_sha,qB2.packet.h_sha])
  if cap is not None:assert c2.map_sha==cap['chart_sha'] and m2.generation==cap['memory_generation']
  prior=() if protected is None else (protected,)
  try:bB,mb=bridge_extend(bA,c2,core,lex,m2,extra_protected=prior)
  except ValueError as ex:result.update(status='physical_bridge_append_refused',reason=str(ex));save();return
  result['B_bridge']=mb;result['B_bridge_sha']=bB.identity;result['protected_history_admitted']=protected is not None;assert bB.factors[:-1]==bA.factors
  if protected is not None:
   r=np.frombuffer(protected.vector,'<f8');dr=float(np.max(abs(bA.apply(r)-bB.apply(r))));assert dr<=1e-8;result['historical_A_numeric_drift']=dr
   old_receipt=receipt_from(hist['carrier'][0]['receipt']);qA2=QualifiedPacket.issue(m2,key(sources[0]['id']))
   result['stale_historical_read_refusal']=refusal(core,'historical_A_not_current_after_B',lambda:field_receipt(bB,c2,core,lex,m2,qA2,PacketPin.capture(qA2,m2),old_receipt))
  save()
  with route(core,lex,session,result['transport']):
   B=teach(1);assert encoder_pin(core)==enc
   if cap is not None:assert data_sha256(B)==cap['B_sha']
   result['fit']['B_stock']=observe(core,fits,True,result['transport']);save()
   bpin=state_hash(core);rp=rng_pin();t=clocks(core);result['B_rest_sha']=bpin
   if cap is not None:
    result['B_rest_matches_original']=bpin==cap['B_rest_sha'];result['original_B_rest_sha']=cap['B_rest_sha']
    current=core.export_runtime_state(reuse_tensors=True,versions={});oldstate=torch.load(original_dir/f'capture_{seed}.B_rest_local.pt',weights_only=False,map_location='cpu')
    def differences(a,b,path=()):
     if data_sha256(a)==data_sha256(b):return []
     if isinstance(a,dict) and isinstance(b,dict):
      out=[]
      for k in sorted(set(a)|set(b),key=str):
       if k not in a or k not in b:out.append(dict(path='.'.join(map(str,(*path,k))),type='missing'))
       else:out.extend(differences(a[k],b[k],(*path,k)))
      return out
     if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)) and len(a)==len(b):return [z for i,(x,y) in enumerate(zip(a,b)) for z in differences(x,y,(*path,i))]
     return [dict(path='.'.join(map(str,path)),type=type(a).__name__,prior_type=type(b).__name__,actual_sha=data_sha256(a),original_sha=data_sha256(b))]
    diff=differences(current,oldstate);result['B_rest_diff']=diff;del current,oldstate
    assert all(v['path'].startswith('bpe_cache.') or v['path'].startswith('core._apical_episode_cache.memory_stamp.') or (v['path'].startswith('core.language_memory_records.') and v['path'].endswith('.observed_at')) for v in diff),'non-bookkeeping original runtime difference'
    # Score receipts are independently required exact. Owner bytes are reported
    # honestly; no original state substitution or concealed cache changes.
    assert [(r['id'],r['position'],r['x']['sha'],r['scores_sha']) for r in result['fit']['B_stock']['rows']]==[(r['id'],r['position'],r['x']['sha'],r['scores_sha']) for r in cap['fit']['B_stock']['rows']]
    save()
   set_projector(core,A);af=observe(core,fits,True,result['transport']);result['fit']['B_prior']=af
   if cap is not None:assert [(r['id'],r['position'],r['x']['sha'],r['scores_sha']) for r in af['rows']]==[(r['id'],r['position'],r['x']['sha'],r['scores_sha']) for r in cap['fit']['A_projector']['rows']]
   oldids={f['id'] for f in fits[:2]};newids={f['id'] for f in fits[2:]};old=[r for r in af['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']];new=[r for r in af['rows'] if r['id'] in newids and r['position']==0 and r['event'] and r['native_eventful']]
   if len(old)!=4 or len(new)!=2 or not all(r['completed_correct'] for r in af['report']['rows'] if r['case_id'] in oldids):result['status']='exact_FIT_gate_refused';set_projector(core,B);save();return
   D,info=materialize(A,B,np.stack([arr(r['x']) for r in old]),np.stack([arr(r['x']) for r in new]),[core.encode_text(sources[1]['answer'])[0]]*2,[True]*2,[False]*2);result['B_admission']=info;save()
   if D is None:result['status']='budget_refused';set_projector(core,B);save();return
   set_projector(core,D);dr=observe(core,fits,True,result['transport']);result['fit']['D_committed']=dr;D_first=D
   if not all(r['completed_correct'] for r in dr['report']['rows']):
    # Established Y466 earned-EOS joint FIT-only rescue: both actual intended
    # first prefixes, exact original first rows, actual eventful next rows.
    # No wrong-prefix EOS or synthetic row; same original A cap.
    eos=[];target=core.encode_text(sources[1]['answer'])[0]
    for v in new:
     rr=[r for r in dr['rows'] if r['id']==v['id']];r0=next((r for r in rr if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in rr if r['position']==1 and r['event'] and r['native_eventful']),None)
     if r0 is None or r0['selected']!=target or r0['x']['sha']!=v['x']['sha'] or r1 is None:break
     eos.append(r1)
    if len(eos)!=2:
     result['status']='actual_FIT_prefix_gate_refused';set_projector(core,B);save();return
    E,ei=materialize(A,B,np.stack([arr(r['x']) for r in old]),np.stack([arr(r['x']) for r in new+eos]),[target]*2+[core.eos_token_id]*2,[True]*4,[False,False,True,True]);result['earned_EOS_admission']=ei;result['earned_EOS_rows']=[dict(id=r['id'],x=r['x'],position=1,actual_prefix=target) for r in eos];save()
    if E is None:result['status']='earned_EOS_budget_refused';set_projector(core,B);save();return
    D=E;set_projector(core,D);dr=observe(core,fits,True,result['transport']);result['fit']['D_joint']=dr
    if not all(r['completed_correct'] for r in dr['report']['rows']):result['status']='actual_joint_FIT_completion_refused';set_projector(core,B);save();return
   if ev is not None:assert data_sha256(D)==ev['seal']['direct_sha'];result['exact_y466_projector_and_score_replay']=True
   result['seal']=dict(D_sha=data_sha256(D),fit_only=True,held_candidates_not_tuned=True);
   if cap is None:torch.save(dict(A=A,B=B,D=D,D_first=D_first,A_sha=data_sha256(A),B_sha=data_sha256(B),D_sha=data_sha256(D)),out.with_suffix('.weights_local.pt'))
   save();print(seed,'B_fit_complete',data_sha256(D)[:8],flush=True)
  # Base native D FIT is complete. Its seal is a baseline checkpoint, not
  # permission to inspect held; robust FIT must qualify first.
  result['base_seal']=result.pop('seal');result['base_D_sha']=data_sha256(D)
  robust,pack=robust_fit(core,lex,session,bB,A,B,D,fits,held,result,save,seed)
  if robust is None:
   set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==t
   result['B_restored_exact']=True;result['status']='robust_FIT_refused';save();return
  trees,codecs,plans=pack
  result['seal']=result['robust_seal'];torch.save(dict(A=A,B=B,D=D,D_first=D_first,Robust=robust,A_sha=data_sha256(A),B_sha=data_sha256(B),D_sha=data_sha256(D),robust_sha=data_sha256(robust)),out.with_suffix('.weights_local.pt'))
  result['held_arms']={};save()
  for arm,W in [('baseline_D',D),('robust',robust)]:
   set_projector(core,W);dpin=state_hash(core);dclock=clocks(core);drng=rng_pin();rows=[];result['held_arms'][arm]=dict(projector_sha=data_sha256(W),cases=rows)
   for case in held:
    q,physical,joint=plans[case['source']];pp=dict(case=case,source_pin=q.packet.source_pin,field_sha=q.packet.h_sha,arms=[]);lg=[]
    with route(core,lex,session,lg):rd=observe(core,[case])
    assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
    pp['original_lexical']=dict(read=rd,transport=lg)
    pp['support_plan']=map_info(physical);pp['joint_plan']=serial(joint);ref=None
    for mode in MODES:
     z=obtain_arm(core,lex,session,q,bB,trees,codecs,physical,joint,mode,case,False,ref,dpin,drng,dclock)
     if mode=='carrier_lexical' and z['status']=='complete' and z['carrier'][0]['receipt']['status']=='qualified_support_assisted':ref=unpack(z['transport'][0]['stock_pole'])
     pp['arms'].append(z)
     if z['status']=='complete':print(seed,arm,case['id'],mode,z['read']['report']['rows'][0]['observed_output'],z['read']['report']['rows'][0]['completed_correct'],flush=True)
     else:print(seed,arm,case['id'],mode,z['status'],flush=True)
    rows.append(pp);save()
  set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==t;result['B_restored_exact']=True;result['status']='complete';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--original-dir',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);p.add_argument('--horizon',type=int,choices=(8,24),default=8);a=p.parse_args();run(a.seed,a.assets,a.original_dir,a.out,a.horizon)
