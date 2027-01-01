"""Actual Y466 typed append replay + historical physical protected bridge.
Separate current support-assisted native speech comparisons, no default."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y511.fixture import swap_values,validate
from experiments.knowledge_core_unification.yellow.y575.run import fixture
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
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
from .evaluate import study
from .prefix_fit import base_fit
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y479 import carrier as legacy_carrier
def history_with_diagnostic(core,lex,chart,bridge,m,q,horizon):
 original=legacy_carrier.packed
 def typed(v):return original(torch.from_numpy(np.ascontiguousarray(v).copy()) if isinstance(v,np.ndarray) else v)
 with scoped(legacy_carrier,'packed',typed):return history_read(core,lex,chart,bridge,m,q,horizon)

def receipt_from(d):
 d=dict(d);d['values']=None if d['values'] is None else bytes.fromhex(d['values']);
 if 'positive' in d:d['positive']=tuple(tuple(v) for v in d['positive']);return SupportObservation(**d)
 d['eventful_ticks']=tuple(d['eventful_ticks']);return Receipt(**d)

def run(seed,assets,original_dir,out,horizon=8):
 body,m,states,sources,fits,held=fixture(seed);cap=None;ev=None
 core,lex,chart=make_core(seed,assets,m,sources);session=dict(chart=chart,memory=m,reserved=[s['id'] for s in sources]);ec=chart_start(core,lex,m);b0=bridge_start(ec,core,lex,m);bA,ma=bridge_extend(b0,chart,core,lex,m);result=dict(seed=seed,status='running',horizon=horizon,scope='fresh actual shared-first two-token source-owned HKB continuous amplitude + protected lexical base and measured variable preview robust native sequence; held only after sealed FIT and physical controls',sources=sources,training=[],transport=[],fit={},cases=[],A_bridge=ma,A_bridge_sha=bA.identity,initial_chart_sha=chart.map_sha)
 def save():out.write_text(json.dumps(result,allow_nan=False))
 def teach(i):
  s=sources[i];t=clocks(core);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
  result['training'].append(dict(phase=s['phase'],ticks=clocks(core)[0]-t[0],encoder_pin=encoder_pin(core),chart_sha=session['chart'].map_sha));save();return core.spiking_language_loop.w_projector.detach().clone()
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);enc=encoder_pin(core)
  target=[core.encode_text(s['answer']) for s in sources];assert len(target[0])==len(target[1])==2 and target[0][0]==target[1][0] and target[0][1]!=target[1][1] and all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for s in sources for p in (*s['fit'],*s['held']));result['target_length']=2;result['shared_first']=True;result['target_token_ids']=target
  with route(core,lex,session,result['transport']):
   A=teach(0);assert encoder_pin(core)==enc
   if cap is not None:assert data_sha256(A)==cap['A_sha'] and chart.map_sha==cap['initial_chart_sha']
   af0=observe(core,[h for h in held if h['phase']=='A'] if cap is not None else fits[:2],cap is None,result['transport']);result['A_original_baseline']=af0;result['fresh_no_held_before_seal']=cap is None;save()
   torch.save(dict(A=A,A_sha=data_sha256(A)),out.with_suffix('.weights_local.pt'))
   a_good=all(qualified([z for z in af0['rows'] if z['id']==c['id']],tuple(core.encode_text(c['answer'])))['completed'] for c in fits[:2]) and af0['report']['completed_correct']==2
   if not a_good:result['status']='initial_A_two_token_fit_refusal';save();return
  qA=QualifiedPacket.issue(m,key(sources[0]['id']));protected,hist=history_with_diagnostic(core,lex,chart,bA,m,qA,horizon);result['historical_A']=hist;save();print(seed,'A_history',hist['status'],flush=True)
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
   torch.save(dict(A=A,B=B,A_sha=data_sha256(A),B_sha=data_sha256(B)),out.with_suffix('.weights_local.pt'))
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
   D=base_fit(core,session,A,B,fits,result,save,seed)
   if D is None:
    set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==t;result['B_restored_exact']=True;result['status']='lexical_base_refused';save();return
   set_projector(core,D);assert data_sha256(D)==result['lexical_base_seal']['D_sha'];torch.save(dict(A=A,B=B,D=D,D_first=D,A_sha=data_sha256(A),B_sha=data_sha256(B),D_sha=data_sha256(D)),out.with_suffix('.weights_local.pt'));result['base_D_sha']=data_sha256(D);result['base_seal']=dict(D_sha=data_sha256(D),fit_only=True,held_candidates_not_tuned=True);save();print(seed,'lexical_B_fit_complete',data_sha256(D)[:8],flush=True)
  ok=study(core,lex,session,bB,A,B,D,fits,held,result,save,seed,out)
  set_projector(core,B);assert state_hash(core)==bpin and rng_pin()==rp and clocks(core)==t;result['B_restored_exact']=True;result['status']='complete' if ok else 'robust_or_physical_refused';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=(28481,28483,28487));p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,Path('.'),a.out,8)
