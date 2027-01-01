"""ASAP on the first-class NKB-1 port: one bounded lane-coverage extension.
Uses actual port and continuous component frames, no production changes or target.
Rule pilot, not learned utility or semantics. Baseline cd9c54a.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse,json,random
import numpy as np
import torch
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import digest
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout
from ziwago.memory.native_knowledge_port import _WINDOW
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.organism.evaluation_ownership import require_evaluation_access
try: from .mesh_wave_session import Session,Wave
except ImportError: from mesh_wave_session import Session,Wave

def lane_key(z,r): return (int(z),r.record,r.kind,int(r.index))
def delivery_key(r): return (int(r['zone']),r['record'],r['kind'],int(r['tile']))

@contextmanager
def scoped(owner,arm,rows):
 C=type(owner);orig=C._present_language_window
 def wrapped(self,x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
  if self is not owner or cortical_learning is not False:return orig(self,x,concepts=concepts,cortical_learning=cortical_learning,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows)
  require_evaluation_access(self)
  if self.learning_enabled or self._evaluation_depth<=0 or extra_windows:raise RuntimeError('strict read-only nonstacked scope')
  win=_WINDOW.get()
  if win is None or win.session.owner is not self:raise RuntimeError('NKB window absent')
  first=orig(self,x,concepts=concepts,cortical_learning=False,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=0)
  f1=tuple(first.zone_event_frames)
  intended={lane_key(z,l) for z,ls in win.by_zone.items() for l in ls if l.weight>0}
  first_delivery=list(win.delivered);active1={delivery_key(r) for r in first_delivery if r['dose']>0}
  left=intended-active1;energy=tuple(float(v) for v in (self.chemistry.zone_atp*(1-self.chemistry.zone_ado)).detach().cpu())
  possible=any(energy[z]>=win.session.core.min_energy for z,*_ in left)
  take=(arm in ('fixed2','repeat_lanes') or arm=='coverage_rule' and bool(left) and possible and bool(active1) and len(f1)==4)
  if str(self.chemistry.phase)!='awake':take=False
  r=dict(mode=arm,first_ticks=[int(f.tick_id) for f in f1],first_frame_sha=[digest(f.spikes_by_zone) for f in f1],first_input=digest(x),intended=[list(u) for u in sorted(intended)],first_delivered=[list(u) for u in sorted(active1)],first_remaining=len(left),energy=list(energy),take=take,actual_calls=win.calls)
  if not take:rows.append(r);return first
  # Same global cue, but actual NKB window remains live and its established
  # per-tick role/tile inventory advances. No new external vector or target.
  inventory=win.by_zone
  # Separate physical control: reproduce the original per-zone lane time-slot
  # assignments, but keep the actual clock and chemistry. No timestamp forging.
  if arm=='repeat_lanes':
   win.by_zone={z:(ls[-(len(f1)%len(ls)):]+ls[:-(len(f1)%len(ls))] if ls and len(f1)%len(ls) else ls) for z,ls in inventory.items()}
  try:
   second=self.life.present(self,x,concepts=concepts,plastic_override=False,hippocampal_learning_override=False,dwell_value_signal=None,token_event_at_start=False,dwell_refractory_continuation=False)
  finally:win.by_zone=inventory
  f2=tuple(second.zone_event_frames)
  session=Session(str(self.seed),'same-native-knowledge-window',len(rows),len(f1)+len(f2))
  for seg in (f1,f2):session.add(Wave(str(self.seed),'same-native-knowledge-window',len(rows),int(seg[0].tick_id)-1,int(seg[-1].tick_id),seg))
  out=session.finish(second);total=len(f1)+len(f2)
  out.spike_count_window=torch.cat([first.spike_count_window,second.spike_count_window],dim=0)
  experts={cid:name for w in (first,second) for cid,name in zip(w.active_expert_ids,w.active_expert_names,strict=True)}
  out.active_expert_ids=sorted(experts);out.active_expert_names=[experts[i] for i in out.active_expert_ids]
  for attr in ('combined_spikes','combined_l5_drive','combined_formal_l5_drive','gating_weights'):
   a,b=getattr(first,attr,None),getattr(second,attr,None)
   if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor):setattr(out,attr,(a*len(f1)+b*len(f2))/total)
  out.dwell_telemetry=dict(getattr(second,'dwell_telemetry',{}) or {},actual_ticks=total,blue_coverage_extension=True)
  latest=list(win.delivered[len(first_delivery):]);active2={delivery_key(x) for x in latest if x['dose']>0};new=active2-active1
  r.update(second_ticks=[int(f.tick_id) for f in f2],second_frame_sha=[digest(f.spikes_by_zone) for f in f2],second_delivered=[list(u) for u in sorted(active2)],new_delivered=[list(u) for u in sorted(new)],new_count=len(new),second_dose=sum(x['dose'] for x in latest),second_base_norm=sum(x['base_norm'] for x in latest),final_remaining=len(intended-(active1|active2)),continuous=True)
  rows.append(r);return out
 C._present_language_window=wrapped
 try:yield
 finally:C._present_language_window=orig

def run(root,seed,width):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}));(root/'merges.txt').write_text('#version: 0.2\n')
 torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
 owner=fixture.owner(seed,root);owner.ba44_syntax_enabled=True;owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN);owner.life.cfg.ticks_per_token=4;owner.life.cfg.language_full_window=True
 bank=NativeKnowledgeCore(2,Layout(width=width))
 # Declared synthetic typed observation; no teacher value into source.
 rng=np.random.default_rng(seed+42);sources={k:HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles]) for k in baseline.A_TRAIN+baseline.A_HELD}
 mapping=(6,7);training=[];acquired=[]
 for i,k in enumerate(baseline.A_TRAIN*3):
  h=sources[k]
  with owner.native_knowledge_session(bank,h,mode='observe',budget=2) as s: train=baseline._train_lesson(owner,None,'stock',k,mapping,i+1,'A')
  status=s.learn_observed(h.fingerprint) if train['updates'] else 'native_no_update';acquired.append(status);training.append(train['ticks'])
 cases=[];bank_before=bank.fingerprint()
 for k in baseline.A_TRAIN+baseline.A_HELD:
  pre=capture_native_checkpoint(owner);arms={}
  for arm in ('stop','fixed2','coverage_rule','repeat_lanes'):
   rows=[]
   with owner.native_knowledge_session(bank,sources[k],mode='CB',budget=2) as s:
    with scoped(owner,arm,rows): out=baseline._run_free(owner,None,'stock',k,mapping)
   if capture_native_checkpoint(owner)!=pre or bank_before!=bank.fingerprint():raise RuntimeError('held mutation')
   if not rows or len(s.windows)!=len(rows):raise RuntimeError('window/inference proof')
   for w,r in zip(s.windows,rows,strict=True):
    if w['ticks']!=len(r['first_ticks'])+len(r.get('second_ticks',[])):raise RuntimeError('native port lost extension frames')
    if any(d['dose']>.201*d['base_norm'] for d in w['deliveries']):raise RuntimeError('native port cap')
   arms[arm]=dict(tokens=out['tokens'],eos=out['natural_eos'],exact=out['exact'],finish=out['finish_reason'],ticks=out['ticks'],ca3=out['ca3_query'],rows=rows,windows=s.windows,rollback=True)
  a=arms['stop']['rows'][0]
  for z in arms.values():
   r=z['rows'][0];assert z['ca3']==arms['stop']['ca3'] and all(a[x]==r[x] for x in ('first_ticks','first_frame_sha','first_input','intended','first_delivered','first_remaining','energy'))
  cases.append(dict(key=k,arms=arms,first_window_exact=True))
 return dict(seed=seed,width=width,baseline='cd9c54a5d2d962752f0128b1d3ed92047ff89b78',native_tree='f1ecf8d7dc31b2fcd125f223ab84ad3a0280f9c3',registered_vocab=9,acquisition=acquired,page_count=len(bank.pages),train_ticks=sum(training),physical_ticks=sum(training)+sum(a['ticks'] for c in cases for a in c['arms'].values()),cases=cases,qualification='actual first-class port lane coverage, not learned utility or full language')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--seed',type=int,required=True);p.add_argument('--width',type=int,choices=[256,512],required=True);a=p.parse_args();print(json.dumps(run(a.root,a.seed,a.width),indent=2))
