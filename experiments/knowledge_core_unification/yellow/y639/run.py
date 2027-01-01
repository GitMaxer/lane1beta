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
from .encoder_panel import capture,study
from experiments.knowledge_core_unification.yellow.y637.repair import repair_A
from datetime import datetime,timezone
def before_B_gate():return datetime.now(timezone.utc)<datetime(2027,1,1,13,15,tzinfo=timezone.utc)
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

def run(seed,assets,original_dir,prior_y637,out,horizon=8):
 body,m,states,sources,fits,held=fixture(seed);cap=None;ev=None
 core,lex,chart=make_core(seed,assets,m,sources);session=dict(chart=chart,memory=m,reserved=[s['id'] for s in sources]);ec=chart_start(core,lex,m);b0=bridge_start(ec,core,lex,m);bA,ma=bridge_extend(b0,chart,core,lex,m);result=dict(seed=seed,status='running',horizon=horizon,scope='repeated28487 exact A* repair + genuine B teaching; reciprocal named nonprojector SLL encoders, no held/physical',sources=sources,training=[],transport=[],fit={},cases=[],A_bridge=ma,A_bridge_sha=bA.identity,initial_chart_sha=chart.map_sha)
 def save():out.write_text(json.dumps(result,allow_nan=False))
 def teach(i):
  s=sources[i];t=clocks(core);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
  result['training'].append(dict(phase=s['phase'],ticks=clocks(core)[0]-t[0],encoder_pin=encoder_pin(core),chart_sha=session['chart'].map_sha));save();return core.spiking_language_loop.w_projector.detach().clone()
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);enc=encoder_pin(core)
  target=[core.encode_text(s['answer']) for s in sources];assert len(target[0])==len(target[1])==2 and target[0][0]==target[1][0] and target[0][1]!=target[1][1] and all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for s in sources for p in (*s['fit'],*s['held']));result['target_length']=2;result['shared_first']=True;result['target_token_ids']=target
  expected=json.loads((out.parent/'detached_receipt.json').read_bytes());prior_A=json.loads((original_dir/'actual_28487.json').read_bytes());assert prior_A['status']=='initial_A_two_token_fit_refusal' and chart.map_sha==prior_A['initial_chart_sha'] and bA.identity==prior_A['A_bridge_sha'];W0=loop.w_projector.detach().clone()
  with route(core,lex,session,result['transport']):
   Aorig=teach(0);assert encoder_pin(core)==enc;af0=observe(core,fits[:2],True,result['transport']);result['A_pre_repair']=af0;result['fresh_no_held_before_seal']=True;save();torch.save(dict(W0=W0,Aorig=Aorig,W0_sha=data_sha256(W0),Aorig_sha=data_sha256(Aorig)),out.with_suffix('.weights_local.pt'))
   A,af=repair_A(core,W0,Aorig,af0,fits[:2],result,save,expected,prior_A)
   if A is None:result['status']='A_repair_refused';save();return
   result['A_original_baseline']=af;result['corrected_A_sha']=data_sha256(A);torch.save(dict(W0=W0,Aorig=Aorig,A=A,W0_sha=data_sha256(W0),Aorig_sha=data_sha256(Aorig),A_sha=data_sha256(A)),out.with_suffix('.weights_local.pt'));save();print(seed,'A_repair_complete',data_sha256(A)[:8],flush=True)
  Apath=out.with_suffix('.A_checkpoint_local.pt');Bpath=out.with_suffix('.B_checkpoint_local.pt');Aenc,Ameta=capture(core,Apath);result['A_checkpoint']=Ameta;result['historical_A']=dict(status='not_attempted_no_physical_by_protocol');save()
  pole=arr(result['transport'][-1]['stock_pole']);m2,c2,ext=chart_extend(core,lex,body,m,chart,states,sources,pole);session.update(chart=c2,memory=m2);result['extension']=ext
  qA2=QualifiedPacket.issue(m2,key(sources[0]['id']));qB2=QualifiedPacket.issue(m2,key(sources[1]['id']));u=qA2.packet.h().ravel();v=qB2.packet.h().ravel();assert np.array_equal(u>0,v>0) and np.max(abs(swap_values(u)-v))<1e-12;result['same_support']=dict(positive=int((u>0).sum()),mask_sha=sha256((u>0).tobytes()).hexdigest(),field_l2=float(np.linalg.norm(u-v)),amplitude_swap_exact_max_error=float(np.max(abs(swap_values(u)-v))),source_pins=[qA2.packet.source_pin,qB2.packet.source_pin],field_sha=[qA2.packet.h_sha,qB2.packet.h_sha]);save()
  with route(core,lex,session,result['transport']):B=teach(1);assert encoder_pin(core)==enc
  result['corrected_A_to_B_stock_cap']=norm_delta(B,A);torch.save(dict(W0=W0,Aorig=Aorig,A=A,B=B,W0_sha=data_sha256(W0),Aorig_sha=data_sha256(Aorig),A_sha=data_sha256(A),B_sha=data_sha256(B)),out.with_suffix('.weights_local.pt'));save()
  prior=json.loads(prior_y637.read_bytes());ok=study(core,lex,session,A,B,fits,result,save,Aenc,Ameta,Apath,Bpath,prior);result['status']='complete' if ok else 'prior_native_parity_refused';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--prior-y637',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(28487,a.assets,a.prior,a.prior_y637,a.out,8)
