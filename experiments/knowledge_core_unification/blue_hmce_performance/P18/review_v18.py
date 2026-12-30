#!/usr/bin/env python3
"""Independent isolated CPU native writer and V18 contract review; no Flat owner."""
import hashlib,inspect,json,math,sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent;ENG=HERE.parents[1]/'blue_hmce_engineering';ROOT=HERE.parents[3]
sys.path[:0]=[str(ENG),str(ROOT)]
from temporal_dose_v18 import Slot,Reference,Actual,TemporalDoseLedger,match_slot,tensha,tolerance
from ziwago.cortex.spiking_language import _update_projector
def req(v,m):
 if not v:raise RuntimeError(m)
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def native_trials():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 out=[]
 # 4 MiB tile ≈ 20 rows at full vocab. Probe boundary 20/21/41,
 # contiguous and transposed layout, stochastic and cancellation regimes.
 for i,(rows,layout,base,gain,fraction) in enumerate(((20,'contiguous',.02,.04,.65),(21,'transposed',1.,.04,.65),(41,'contiguous',1.,.19,.65),(21,'contiguous',1e5,.04,.65),(21,'contiguous',0.,.04,0.))):
  gen=torch.Generator().manual_seed(9201+i)
  if layout=='transposed':W=(torch.randn((50257,rows),generator=gen)*base).T
  else:W=torch.randn((rows,50257),generator=gen)*base
  x=torch.randn(rows,generator=gen);s=torch.randn(50257,generator=gen);e=-torch.softmax(s,dim=0);e[102+i]+=1.
  before=tensha(W);reference=W.clone(memory_format=torch.preserve_format)
  raw,stock=_update_projector(reference,x,e,gain,optimizer='sgd',weight_decay=0)
  goal=fraction*stock;proposal=match_slot(W,x,e,gain,goal)
  req(tensha(W)==before,'search is read-only')
  y=x if proposal['scale']==1 else x*proposal['scale'];w=W.clone(memory_format=torch.preserve_format)
  raw1,actual=_update_projector(w,y,e,gain,optimizer='sgd',weight_decay=0)
  cert=proposal['certificate'];req(cert['before']==before and cert['expected_after']==tensha(w) and cert['rounded_delta_sha']==tensha(w-W) and cert['write_read_sha']==tensha(y) and cert['error_sha']==tensha(e) and cert['rounded_norm']==actual==proposal['actual'] and actual<=goal,'exact actual native rounded writer all digests/scalar')
  out.append(dict(rows=rows,vocab=50257,layout=layout,base=base,gain=gain,fraction=fraction,stock_actual=stock,target=goal,actual=actual,underfill=proposal['underfill'],qualified=proposal['qualified'],probes=proposal['evaluations'],W_after_exact=True,delta_sha_exact=True,unchanged_search=True))
 return out
def a(s,t0,t1,before,after,applied,eventful=True):return Actual(s,eventful,applied,t0,t1,before,after,int(eventful),h(f'{s.index}|{before}|{after}'))
def counterexamples():
 s0=Slot(0,h('A'),'L0',0,'ONSET',h('T0'));s1=Slot(1,h('A'),'L0',1,'STOP',h('T1'));ref=(Reference(s0,1.,True,h('r0')),Reference(s1,1.,True,h('r1')))
 # Tampered public immutable-looking configuration after first slot: no stock owner here.
 l=TemporalDoseLedger(ref);l.settle(a(s0,0,4,h('w0'),h('w1'),.65));l.fraction=.8;l.settle(a(s1,4,8,h('w1'),h('w2'),.8));mut=l.summary()
 req(mut['qualified'] and mut['target_by_phase']['STOP']==.8,'demonstrate mutable fraction accepted')
 # Different reference objects can likewise replace same slot and alter target.
 l=TemporalDoseLedger(ref);l.settle(a(s0,0,4,h('w0'),h('w1'),.65));l.reference=(ref[0],Reference(s1,2.,True,h('r1-new')));l.settle(a(s1,4,8,h('w1'),h('w2'),1.3));mut2=l.summary()
 req(mut2['qualified'] and mut2['target_by_phase']['STOP']==1.3,'demonstrate reference substitution accepted')
 # Equal W norm path and total tick envelope with unequal physical slot lengths.
 def timeline(t):
  l=TemporalDoseLedger(ref);l.settle(a(s0,0,t,h('w0'),h('w1'),.65));l.settle(a(s1,t,8,h('w1'),h('w2'),.65));return l.summary()
 q0,q1=timeline(4),timeline(2);req(q0==q1 and q0['qualified']and q0['event_mask_match'],'different physical slot timing invisible to summary')
 # Component intentionally separates mask; parent strict runner must AND both.
 zero=(Reference(s0,0.,False,h('zero')),);l=TemporalDoseLedger(zero);l.settle(a(s0,0,4,h('w0'),h('w0'),0.,True));z=l.summary()
 req(z['qualified'] and not z['event_mask_match'],'zero-slot event mask differs separately')
 return dict(mutable_fraction=dict(original=.65,substituted=.8,summary=mut),mutable_reference=dict(original_stop=.65,substituted_stop=1.3,summary=mut2),same_norm_and_total_ticks_different_slot_durations=dict(left=[4,4],right=[2,6],summary_identical=True),zero_target_event_mask_mismatch=dict(dose_qualified=z['qualified'],event_mask_match=z['event_mask_match'],runner_must_AND=True))
if __name__=='__main__':
 p=HERE/'result.json';d=dict(scope='isolated writer/component audit, no native owner and no acquisition',native_writer_source_sha=hashlib.sha256(inspect.getsource(_update_projector).encode()).hexdigest(),native_trials=native_trials(),counterexamples=counterexamples());p.write_text(json.dumps(d,indent=2,allow_nan=False));print(len(d['native_trials']),'exact native isolated trials; counterexamples reproduced')
