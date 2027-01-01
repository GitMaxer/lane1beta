"""Actual causal adaptive g routing pilot; sealed Y489/Y493 policy.
Dynamic delivery only after pre-state predicts opportunity; actual event and
branch inverse are mandatory. 64 actual host ticks max, no answer/decoder.
Independent correct/sham/zero stock-shadow owner rollbacks, exact comparison.
"""
import argparse,json,random,math
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
from dataclasses import asdict
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities,branch_increment
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair
from experiments.knowledge_core_unification.yellow.y483.capture import before
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features
from experiments.knowledge_core_unification.yellow.y493.live import load_live,features_for_tick,audit_live,BASE_SHA,CHOICES_SHA
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,deliver,transition,audit,compare_strict,check_plan_current,unpack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(27971,27973,27977);PROMPT='Observe the neutral laboratory reference.';MODES=('correct','sham');CONTROLS=('adaptive','frozen','shuffle')

def query(core):return core._prepare_language_query(PROMPT,core.compute_stimulus_vec64(core.encode_text(PROMPT)),fast=False,hippocampal_learning_override=False)

def warm(core):
 hist=[];frames=[];tick=core.life.tick;start=clocks(core)
 def hook(*a,**kw):
  o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);hist.append(opportunities(ff)[0,:,0].tolist());return o
 with scoped(core.life,'tick',hook):query(core)
 assert len(hist)==8 and clocks(core)==(start[0]+8,start[1]+8);return hist,frames

def trial(core,q,m,codecs,policy,plan,hist0,mode,policy_factory):
 trees=[c.dendrite for c in core.moe_cortex.columns];baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);start=clocks(core);hist=[list(v) for v in hist0];state=begin(plan,start[0]);records=[];tail=[];decision=None;pre_pair=None;deliveries={};raw_rows={};slot=0;actual=0;tick=core.life.tick;result=dict(mode=mode,baseline=pin,start=start,status='running',records=records,tail=tail)
 before_h=q.validate(m).payload;check_plan_current(plan,q.packet.h().reshape(2,128),q.packet.source_pin,[c.map_sha for c in codecs],policy)
 def hook(*a,**kw):
  nonlocal state,decision,pre_pair,deliveries,raw_rows,slot,actual
  x=a[1] if len(a)>1 else kw['x'];st=clocks(core);assert st[0]==st[1] and st[0]==start[0]+actual;pre=None;deliveries={};raw_rows={};decision=None
  if state.status=='running':
   pre=before(core,x,hist[-8:],0,slot);pre['clock']=list(pre['clock']);pre_pair=features_for_tick(pre,st[0]+1,pre_features);decision=propose(plan,state,policy,pre_pair,tick=st[0]+1,mode=mode)
  o=tick(*a,**kw);end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];actual+=1;hist.append(opportunities(ff)[0,:,0].tolist());slot+=1
  if decision is not None:
   readback=[]
   for z in range(2):
    row=raw_rows.get(z);c=codecs[z]
    if row is not None and np.any(unpack(deliveries[z]['realized'])>0):
     try:raw=branch_increment(trees[z],row);readback.append(raw[list(c.actual_branches)].tolist())
     except ValueError as ex:row['readback_refusal']=str(ex);readback.append(None)
    else:readback.append(None)
   state,rec=transition(plan,state,decision,[deliveries.get(z) for z in range(2)],ff[0],readback);gu=policy.update_after(pre_pair,decision,ff[0]);records.append(dict(pre=pre,receipt=rec,branch_rows=[raw_rows.get(z) for z in range(2)],g_update=gu))
  else:tail.append(dict(frame=ff[0],deliveries=[deliveries.get(z) for z in range(2)]))
  decision=None;return o
 try:
  with ExitStack() as st:
   st.enter_context(scoped(core.life,'tick',hook))
   for z,tr in enumerate(trees):
    orig=tr.step;c=codecs[z]
    def dstep(*a,_z=z,_t=tr,_orig=orig,_c=c,**kw):
     if decision is None:
      xx=(a[0] if a else kw['x_in']).detach().cpu().contiguous().numpy();deliveries[_z]=deliver(packed(torch.zeros(_c.width,dtype=torch.float32)),xx);return _orig(*a,**kw)
     if _z in deliveries:raise RuntimeError('duplicate current branch call')
     _c.verify(_t);q.validate(m);x=a[0] if a else kw['x_in'];xx=x.detach().cpu().contiguous().numpy();r=deliver(decision['targets'][_z],xx,adjust=allocate);u=x.new_tensor(unpack(r['configured'])).reshape(x.shape);y=x+u;assert torch.equal(y-x,u);row=dict(raw_input=packed(x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core));o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));row['branch_v']=packed(_t.branch_v);deliveries[_z]=r;raw_rows[_z]=row;return o
    st.enter_context(scoped(tr,'step',dstep))
   for _ in range(8):
    slot=0;query(core);assert slot==8
    if state.status!='running':break
  assert state.status!='running' and actual<=64 and actual==len(records)+len(tail) and len(tail)<=7 and q.validate(m).payload==before_h and learned(core)==wt
  # Native transport qualification is stricter than completion of an
  # expected-delivery branch route. Reconstruct actual positive values only;
  # omitted positions are source-verified structural zeros, not physical.
  v=np.zeros((2,128),float);seen=np.zeros((2,128),bool)
  if mode!='stock_shadow':
   for row in records:
    r=row['receipt']
    for z,b in enumerate(r['decision']['batches']):
     if b is None or not r['qualified'][z]:continue
     ba=plan.batches[z][b];observed=np.asarray(r['readback'][z]);
     for p,j in zip(ba.positions,ba.branches,strict=True):assert not seen[z,p];v[z,p]=observed[j]/plan.scale;seen[z,p]=True
   h=q.packet.h().reshape(2,128);positive=h>0;error=float(np.max(abs(v-h)));qualified=bool(state.status=='support_complete' and np.array_equal(seen,positive) and error<=1e-4);result['field']=dict(status='qualified_support_assisted' if qualified else 'refused',observed_positive=int(seen.sum()),required_positive=int(positive.sum()),declared_structural_zeros=int((~positive).sum()),max_error=error,values=v.tolist() if qualified else None)
  replay=audit_live(plan,policy_factory(),start[0],mode,records,pre_adapter=pre_features,adjust=allocate);assert replay['chain']==state.chain and tuple(replay['g_final_state'])==policy.state_pins()
  from experiments.knowledge_core_unification.yellow.y485.online import audit_trailing
  assert audit_trailing(replay,tail)['physical_ticks']==actual
  result.update(status=state.status,physical_ticks=actual,route_ticks=state.index,tail_ticks=len(tail),spent=state.spent,cursor=state.cursor,chain=state.chain,final_clocks=clocks(core),g_receipt_sha=replay['g_receipt_sha'],g_final_state=replay['g_final_state'],g_envelope_changes=replay['g_envelope_changes'],g_updates=replay['g_updates'],end_sha=state_hash(core),end_rng=rng_pin(),h_unchanged=True);return result
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start and learned(core)==wt

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--policy',type=Path);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);out=a.directory/f'{seed}.json';d=dict(seed=seed,trained=seed==27973,physical_ticks=0,attempts=[],status='running',base_sha=sha256(a.base.read_bytes()).hexdigest(),seal_sha=sha256(a.seal.read_bytes()).hexdigest())
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['physical_ticks']+=clocks(core)[0]-t[0]
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];positions=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(trees,positions);d['codecs']=[asdict(c) for c in cs];hist,frames=warm(core);d['warmup']=frames;d['physical_ticks']+=8;save();w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed)
  for i in range(4):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));pin=q.validate(m);rec=dict(source=i,field_sha=pin.h_sha,source_pin=pin.source_pin,policies={});d['attempts'].append(rec)
   for control in CONTROLS:
    def make_live():return load_live(a.base,a.seal,score_mode='voltage',control=control,owner=seed,start_tick=clocks(core)[0])
    # Trial factory must bind the original pre-arm clock, not the terminal
    # clock during independent audit inside the trial.
    start=clocks(core)[0]
    def fresh():return load_live(a.base,a.seal,score_mode='voltage',control=control,owner=seed,start_tick=start)
    policy=fresh();plan=make_plan(pin.h().reshape(2,128),cs,packet_pin=pin.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);rr=dict(plan=asdict(plan),policy_pin=policy.identity,arms={});rec['policies'][control]=rr
    for mode in MODES:
     r=trial(core,q,m,cs,fresh(),plan,hist,mode,fresh);d['physical_ticks']+=r['physical_ticks'];rr['arms'][mode]=r;save();print(seed,i,control,mode,r['status'],r.get('field',{}).get('status'),r['route_ticks'],r['g_envelope_changes'],flush=True)
    rr['strict']=compare_strict({'rows':[x['receipt'] for x in rr['arms']['correct']['records']]},{'rows':[x['receipt'] for x in rr['arms']['sham']['records']]});rr['strict']['physical_window_match']=rr['arms']['correct']['physical_ticks']==rr['arms']['sham']['physical_ticks'];save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
