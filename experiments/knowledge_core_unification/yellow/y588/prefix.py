"""Experimental partial native router inspection; never physical event authority."""
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass
import time
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit

class PrefixStop(BaseException):
 """Unique instance thrown only after actual router return."""
class PrefixRefusal(RuntimeError):pass

def require(ok,message):
 if not ok:raise PrefixRefusal(message)

def receipt(ids,gate,tick,argument_sha):
 ids=list(ids);a=gate.detach().cpu().contiguous().numpy();require(len(ids)==2 and len(set(ids))==2 and all(type(z) is int and 0<=z<4 for z in ids),'actual native top2 order');require(a.shape==(4,) and a.dtype==np.float32 and np.isfinite(a).all() and all(a[z]>0 for z in ids) and all(a[z]==0 for z in range(4) if z not in ids),'actual finite FP32 gate support')
 require(len(tick)==2 and tick[0]==tick[1] and type(tick[0]) is int and tick[0]>=1 and isinstance(argument_sha,str) and len(argument_sha)==64,'current native receipt scope')
 r=dict(active=ids,gate=packed(gate),tick=list(tick),argument_sha=argument_sha,physical_authority=False,scope='actual_router_only');return dict(r,sha=digest(r))

def verify(r):
 require(r['sha']==digest({k:v for k,v in r.items() if k!='sha'}) and r['physical_authority'] is False and r['scope']=='actual_router_only','router receipt scope and integrity')
 v=receipt(r['active'],torch.from_numpy(unpack(r['gate']).copy()),r['tick'],r['argument_sha']);require(digest(v)==digest(r),'router receipt exact replay');return True

def match(a,b):
 verify(a);verify(b);require(digest(a)==digest(b),'actual same-current router receipt changed');return True

def no_authority(r):
 verify(r);return dict(physical_authority=False,kind='router_prefix_only',route_sha=r['sha'],requires_actual_current_event_branch=True)

@contextmanager
def observe(core,stop=None):
 """Observe router only inside the actual Moe.step call. No forced route."""
 moe=core.moe_cortex;route=moe.route_top_k_columns;step=moe.step;records=[];depth=0;counts=dict(column=0,dendrite=0,pyr=0,mesh=0)
 def observed(*a,**kw):
  require(depth==1 and not records,'router outside unique native Moe.step')
  forced=kw.get('forced_expert_ids',a[4] if len(a)>4 else None);require(forced is None,'forced native route is not permitted')
  arg=data_sha256(dict(args=a,kwargs=kw));ids,gate=route(*a,**kw);r=receipt(ids,gate,clocks(core),arg);records.append(r)
  if stop is not None:
   require(not any(counts.values()),'cortical local event before prefix');raise stop
  return ids,gate
 def observed_step(*a,**kw):
  nonlocal depth
  require(depth==0,'nested native Moe.step');depth+=1
  try:return step(*a,**kw)
  finally:depth-=1
 def count(name,orig):
  def fn(*a,**kw):
   counts[name]+=1
   require(stop is None,'unexpected cortex local call before prefix')
   return orig(*a,**kw)
  return fn
 with ExitStack() as st:
  st.enter_context(scoped(moe,'route_top_k_columns',observed));st.enter_context(scoped(moe,'step',observed_step))
  for c in moe.columns:
   for name,o,method in [('column',c,'step'),('dendrite',c.dendrite,'step'),('pyr',c.pyr,'step')]:st.enter_context(scoped(o,method,count(name,getattr(o,method))))
  mesh=moe.synaptic_mesh;st.enter_context(scoped(mesh,'integrate',count('mesh',mesh.integrate)))
  yield dict(records=records,counts=counts)

def pins(core,q,m):
 return dict(owner=state_hash(core),rng=rng_pin(),clock=list(clocks(core)),weight=learned(core),h_sha=q.validate(m).h_sha,source_pin=q.packet.source_pin,life_id=id(core.life))

def inspect(core,x,q,m):
 """Actual prefix transaction using documented fail-stop + native snapshot restore.
 Any non-sentinel error remains an error; one exact healthy restoration is
 attempted before propagation, never clear_torn_state or direct state mutation.
 """
 life=core.life;require(life.torn_tick_report is None and getattr(core,'external_sleep_phase_fn',None) is None,'healthy and no external callback');require_quiescent_prediction_credit(core.spiking_language_loop,'Y588 router-only prefix')
 t=time.perf_counter();before=pins(core,q,m);snap=life.export_tick_snapshot(core);root=data_sha256(snap);require(snap['runtime_version']==2 and set(snap['roots'])=={'life','chemistry','son_column','moe_cortex'},'native complete tick snapshot')
 sentinel=PrefixStop('Y588 actual router-only inspection');obs=None;report=None;seen=False;start=time.perf_counter()
 try:
  with observe(core,sentinel) as obs:
   life.tick(core,x,hippocampal_learning_override=False)
  raise PrefixRefusal('native tick returned without router prefix sentinel')
 except PrefixStop as exc:
  require(exc is sentinel,'unexpected prefix sentinel instance');seen=True;report=life.torn_tick_report
  require(report is not None and report['contract']=='fail_stop' and report['error_type']==type(sentinel).__name__ and report['error_message']==str(sentinel),'native fail-stop latch missing or different')
  require(obs is not None and len(obs['records'])==1 and not any(obs['counts'].values()),'exactly one real route, zero cortical local calls')
  require(obs['records'][0]['tick']==[before['clock'][0]+1,before['clock'][1]+1] and report['chemistry_tick']==before['clock'][0]+1 and report['cortex_global_clock_tick']==before['clock'][1]+1,'partial native clock boundary')
 finally:
  partial_seconds=time.perf_counter()-start
  life.restore_tick_snapshot(core,snap)
  after=pins(core,q,m);require(life.torn_tick_report is None and core.life is life and after==before and data_sha256(life.export_tick_snapshot(core))==root,'complete snapshot, owner, RNG, clock, learned and source rollback')
 require(seen,'missing actual prefix');r=obs['records'][0];verify(r)
 return dict(route=r,snapshot_sha=root,owner_before={k:v for k,v in before.items() if k!='life_id'},restored_owner_exact=True,torn_latch_restored=True,local_calls=obs['counts'],partial_attempts=1,full_native_ticks=0,physical_authority=False,partial_seconds=partial_seconds,wall_seconds=time.perf_counter()-t)
