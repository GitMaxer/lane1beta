"""Y507 actual FP32 versus common real-dyadic dose on fixed constraint-assisted carrier.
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
from ..y427.authority import QualifiedPacket
from ..y427.native_adapter import scoped,packed
from ..y434.calibration import state_hash,clocks,rng_pin
from ..y440.exact import allocate
from ..y448.run import frame,learned
from ..y451.event import opportunities,branch_increment
from ..y473.sparse_codec import pair
from ..y483.capture import before
from ..y483.adapter import pre_features
from ..y483.opportunity import Policy
from ..y485.online import make_plan,begin,propose,deliver,transition,audit,compare_strict,check_plan_current,unpack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ..y436.minimax_schedule import PacketPin
from ..y499.simplex import build,transport,reconstruct
from . import route as real_route
SEEDS=(28061,28063,28067);PROMPT='Observe the neutral laboratory reference.';MODES=('correct','sham');POLICY_SHA='67d080c6008da2c4ef14d042542734472b32e85bd5022a663d616eed39b46a7d'

def get_policy(assets,explicit=None):
 p=explicit if explicit is not None else assets/'experiments/knowledge_core_unification/yellow/y483/seal.json';raw=p.read_bytes();assert sha256(raw).hexdigest()==POLICY_SHA;d=json.loads(raw)['models']['threshold'];return Policy(**{k:tuple(v) if isinstance(v,list) else v for k,v in d.items()})

def query(core):return core._prepare_language_query(PROMPT,core.compute_stimulus_vec64(core.encode_text(PROMPT)),fast=False,hippocampal_learning_override=False)

def warm(core):
 hist=[];frames=[];tick=core.life.tick;start=clocks(core)
 def hook(*a,**kw):
  o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);hist.append(opportunities(ff)[0,:,0].tolist());return o
 with scoped(core.life,'tick',hook):query(core)
 assert len(hist)==8 and clocks(core)==(start[0]+8,start[1]+8);return hist,frames

def trial(core,q,m,codecs,policy,plan,hist0,mode,representation,simplex=None):
 trees=[c.dendrite for c in core.moe_cortex.columns];baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);start=clocks(core);hist=[list(v) for v in hist0];state=begin(plan,start[0]);use_real=representation=='real';records=[];tail=[];decision=None;deliveries={};raw_rows={};slot=0;actual=0;tick=core.life.tick;result=dict(mode=mode,baseline=pin,start=start,status='running',records=records,tail=tail)
 before_h=q.validate(m).payload;pin_packet=PacketPin.capture(q,m);drive=q.packet.h().reshape(2,128) if simplex is None else transport(simplex,q,m,pin_packet);check_plan_current(plan,drive,q.packet.source_pin,[c.map_sha for c in codecs],policy)
 def hook(*a,**kw):
  nonlocal state,decision,deliveries,raw_rows,slot,actual
  x=a[1] if len(a)>1 else kw['x'];st=clocks(core);assert st[0]==st[1] and st[0]==start[0]+actual;pre=None;deliveries={};raw_rows={};decision=None
  if state.status=='running':
   pre=before(core,x,hist[-8:],0,slot);decision=(real_route.propose if use_real else propose)(plan,state,policy,[pre_features(pre,z) for z in range(2)],tick=st[0]+1,mode=mode)
  o=tick(*a,**kw);end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];actual+=1;hist.append(opportunities(ff)[0,:,0].tolist());slot+=1
  if decision is not None:
   readback=[]
   for z in range(2):
    row=raw_rows.get(z);c=codecs[z]
    if row is not None and np.any(unpack(deliveries[z]['realized'])>0):
     try:raw=branch_increment(trees[z],row);readback.append(raw[list(c.actual_branches)].tolist())
     except ValueError as ex:row['readback_refusal']=str(ex);readback.append(None)
    else:readback.append(None)
   state,rec=(real_route.transition if use_real else transition)(plan,state,decision,[deliveries.get(z) for z in range(2)],ff[0],readback);records.append(dict(pre=pre,receipt=rec,branch_rows=[raw_rows.get(z) for z in range(2)]))
  else:tail.append(ff[0])
  decision=None;return o
 try:
  with ExitStack() as st:
   st.enter_context(scoped(core.life,'tick',hook))
   for z,tr in enumerate(trees):
    orig=tr.step;c=codecs[z]
    def dstep(*a,_z=z,_t=tr,_orig=orig,_c=c,**kw):
     if decision is None:return _orig(*a,**kw)
     if _z in deliveries:raise RuntimeError('duplicate current branch call')
     _c.verify(_t);q.validate(m);x=a[0] if a else kw['x_in'];xx=x.detach().cpu().contiguous().numpy();r=real_route.deliver(plan,decision,_z,xx) if use_real else deliver(decision['targets'][_z],xx,adjust=allocate);y=x.new_tensor(unpack(r['actual_input'])).reshape(x.shape) if use_real else x+x.new_tensor(unpack(r['configured'])).reshape(x.shape);assert np.array_equal(y.detach().cpu().contiguous().numpy(),unpack(r['actual_input'])) if use_real else torch.equal(y-x,x.new_tensor(unpack(r['configured'])).reshape(x.shape));row=dict(raw_input=packed(x),actual_input=packed(y),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core));o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));row['branch_v']=packed(_t.branch_v);deliveries[_z]=r;raw_rows[_z]=row;return o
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
   h=q.packet.h().reshape(2,128);positive=drive>0;error=float(np.max(abs(v-drive)));qualified=bool(state.status=='support_complete' and np.array_equal(seen,positive) and error<=1e-4)
   if simplex is None:
    result['field']=dict(status='qualified_support_assisted' if qualified else 'refused',observed_positive=int(seen.sum()),required_positive=int(positive.sum()),declared_structural_zeros=int((~positive).sum()),max_error=error,values=v.tolist() if qualified else None)
   else:
    evidence=sha256(json.dumps(records,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    obs=tuple(np.flatnonzero(seen.ravel()).tolist())
    reconstructed=reconstruct(simplex,q,m,pin_packet,obs,v.ravel()[list(obs)],physical_source_sha=evidence)
    field=asdict(reconstructed);field['values']=np.frombuffer(reconstructed.values,dtype='<f8').reshape(2,128).tolist() if reconstructed.values is not None and qualified else None
    if not qualified:field['status']='refused'
    field.update(observed_positive=int(seen.sum()),required_positive=int(positive.sum()),declared_structural_zeros=len(simplex.zeros),derived_positive=len(simplex.derived),drive_error=error)
    result['field']=field
  result.update(status=state.status,physical_ticks=actual,route_ticks=state.index,tail_ticks=len(tail),spent=state.spent,cursor=state.cursor,chain=state.chain,final_clocks=clocks(core));return result
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start and learned(core)==wt

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--policy',type=Path);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);out=a.directory/f'{seed}.json';d=dict(seed=seed,trained=seed==28063,physical_ticks=0,attempts=[],status='running',policy_file_sha=POLICY_SHA)
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['physical_ticks']+=clocks(core)[0]-t[0]
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];positions=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(trees,positions);d['codecs']=[asdict(c) for c in cs];policy=get_policy(a.assets,a.policy);d['policy_pin']=policy.identity;hist,frames=warm(core);d['warmup']=frames;d['physical_ticks']+=8;save();w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed)
  for i in range(4):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));pin=q.validate(m);packet_pin=PacketPin.capture(q,m);simplex=build(q,m);rec=dict(source=i,field_sha=pin.h_sha,source_pin=pin.source_pin,simplex=asdict(simplex),representations={});d['attempts'].append(rec)
   for representation,plan_s in [('fp32',simplex),('real',simplex)]:
    drive=pin.h().reshape(2,128) if plan_s is None else transport(plan_s,q,m,packet_pin)
    plan=make_plan(drive,cs,packet_pin=pin.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);rr=dict(plan=asdict(plan),arms={});rec['representations'][representation]=rr
    for mode in MODES:
     r=trial(core,q,m,cs,policy,plan,hist,mode,representation,plan_s);d['physical_ticks']+=r['physical_ticks'];rr['arms'][mode]=r;save();print(seed,i,representation,mode,r['status'],r.get('field',{}).get('status'),r['route_ticks'],flush=True)
    rr['strict']=real_route.compare_strict([x['receipt'] for x in rr['arms']['correct']['records']],[x['receipt'] for x in rr['arms']['sham']['records']]) if representation=='real' else compare_strict({'rows':[x['receipt'] for x in rr['arms']['correct']['records']]},{'rows':[x['receipt'] for x in rr['arms']['sham']['records']]});rr['strict']['physical_window_match']=rr['arms']['correct']['physical_ticks']==rr['arms']['sham']['physical_ticks'];save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
