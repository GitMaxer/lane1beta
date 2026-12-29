#!/usr/bin/env python3
"""Fresh owner PRE-A seed2903 source alias localization, no acquisition or target steering."""
import argparse,base64,contextlib,functools,hashlib,inspect,json,math,random,resource,sys,time
from pathlib import Path
import numpy as np
import acquired_position_runner as ar
SOURCE_SHA="41c153964f1025b85fb661b6aa7a5269b21b9b73dca6ce9f7592c9e451d09ca8"
PRIOR_SHA="c4cc641f1928f486806990c5c94175d00064c5987d996b8eca356fd8c90687c8"
OWNER="8902fd4a51076973f0c85d41b4e4d0cfe5897c5e5a016a82ab757209e9448878"
KEYS=("A-0-0","A-1-0","A-0-2","A-1-2","A-2-0","A-3-0")
MODES=("stock","ordered","sham","opposite")
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def tensor(x):
 import torch
 if x is None:return None
 req(isinstance(x,torch.Tensor)and x.numel()<=4096,"unexpected capture tensor")
 a=x.detach().cpu().contiguous().numpy();req(np.isfinite(a).all(),"nonfinite source tensor")
 b=a.tobytes();return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha(b),b64=base64.b64encode(b).decode())
def choose(native,chosen,mode):
 import torch
 from torch.nn import functional as F
 n=F.normalize(native,dim=0);c=F.normalize(chosen,dim=0);co=(n*c).sum();t=c-co*n;r=t.norm()
 req(torch.isfinite(n).all()and torch.isfinite(c).all()and float(r)>1e-6,"unqualified angle control")
 if mode=="opposite":u=-t/r
 elif mode=="sham":
  z=t.roll(32);z=z-(z*n).sum()*n;z=z-(z*t).sum()*t/(r*r)
  req(float(z.norm())>1e-6,"unqualified fixed sham direction");u=z/z.norm()
 elif mode=="ordered":return chosen
 else:raise ValueError("mode")
 out=F.normalize(co*n+r*u,dim=0)
 req(abs(float((out*n).sum()-co))<2e-6 and abs(float(out.norm())-1)<2e-6,"angle/norm mismatch")
 return out
@contextlib.contextmanager
def observe_source(core,mode):
 from ziwago.cognition.language import query_preparation as qp
 rows=[];phase={"prep":False,"distribution":None};core_hooks=[];life=core._require_life();ro=core.dendritic_plateau_readout
 def push(stage,**d):rows.append(dict(stage=stage,tick=int(core.chemistry.tick),**d));req(len(rows)<=512,"capture cap")
 def select(obj,name,wrap):
  original=getattr(obj,name);return ar.hook(obj,name,functools.wraps(original)(wrap(original)))
 def ids_wrap(original):
  def f(ids):
   out=original(ids);push("primary_filter",input=list(ids),selected=list(out));return out
  return f
 def stimulus_wrap(original):
  def f(ids):
   caller=inspect.currentframe().f_back;where=(caller.f_code.co_name,caller.f_lineno)
   result=original(ids);push("stimulus_vector",ids=list(ids),caller=list(where),vector=tensor(result));return result
  return f
 def cleanup_wrap(original):
  def f(q,*a,**kw):
   s=kw.get("q_sdr2048",a[0]if a else None);start=int(core.chemistry.tick);p,info=original(q,*a,**kw)
   push("ca3_cleanup",q=tensor(q),sdr=tensor(s),pole=tensor(p),candidates=[dict(score=float(v),vector=tensor(z))for v,z in info],top_index=int(ro.last_top_pole_idx),no_match=bool(ro.last_ca3_no_match),resonance=float(ro.last_top_pole_resonance),start_tick=start)
   return p,info
  return f
 def query_wrap(original):
  def f(prompt,q_raw,*a,**kw):
   push("raw_query",prompt=prompt,vector=tensor(q_raw),bindings=dict(kw.get("role_filler_bindings")or{}));phase["prep"]=True
   try:q,p,out=original(prompt,q_raw,*a,**kw)
   finally:phase["prep"]=False
   push("selected_query",q=tensor(q),poles=[tensor(x)for x in p],indices=list(core.last_selected_ca3_pole_indices),resonances=list(core.last_selected_ca3_pole_resonances),saliences=list(core.last_selected_ca3_pole_saliences));return q,p,out
  return f
 def sequence_wrap(original):
  def f(q,p=None,*a,**kw):
   push("preparation",q=tensor(q),poles=[tensor(x)for x in p]if p is not None else None);return original(q,p,*a,**kw)
  return f
 def component_wrap(original):
  def f(q,prefix,pos,*a,**kw):
   phase["distribution"]=pos
   try:result=original(q,prefix,pos,*a,**kw)
   finally:phase["distribution"]=None
   out=result[1];push("decoder_component",pos=pos,prefix=list(prefix),q=tensor(q),presented=tensor(out.presented_input),read=tensor(core.spiking_language_loop.decoder_input(core.spiking_language_loop.last_features)))
   return result
  return f
 def tick_wrap(original):
  def f(owner,x,*a,**kw):
   before=int(core.chemistry.tick);req(owner is core,"foreign physical owner");inp=tensor(x);out=original(owner,x,*a,**kw);end=int(core.chemistry.tick)
   fs=tuple(out.zone_event_frames);req(end==before+1 and len(fs)==1 and fs[0].tick_id==end,"actual tick/frame mismatch")
   z=fs[0];push("physical",before=before,prep=phase["prep"],position=phase["distribution"],input=inp,active=list(z.active_zone_ids),weights=tensor(z.zone_weights),spikes=tensor(z.spikes_by_zone),mesh=tensor(z.mesh_activity),winner=tensor(z.mesh_winner_zones),final=tensor(z.mesh_final_source),router=tensor(z.router_input))
   return out
  return f
 # Original prompt-only ordered residual with all actual sensory IDs; only final angle/control
 # is changed, and the same changed q enters BOTH original preparation and decode route.
 original_finish=qp.finish_ordered_residual
 def finish(native_core,native,raw,report=None):
  req(native_core is core,"foreign residual owner")
  chosen,r=original_finish(native_core,native,raw,report);out=choose(native,chosen,mode)
  push("ordered_residual",prompt_ids=list(r["prompt_ids"]),sensory_ids=list(r["sensory_ids"]),native=tensor(native),raw=tensor(raw),original=tensor(chosen),chosen=tensor(out),cosine=float((native/native.norm()*out/out.norm()).sum()))
  if mode!="ordered":r=dict(r,chosen_pole=out.detach().cpu().numpy().copy())
  return out,r
 with contextlib.ExitStack()as stack:
  for obj,name,wrapper in ((core,"clause_content_ids",ids_wrap),(core,"compute_stimulus_vec64",stimulus_wrap),(ro,"clean_up_stimulus_in_ca3_attractor",cleanup_wrap),(core,"_prepare_language_query",query_wrap),(core,"_prepare_language_sequence",sequence_wrap),(core,"_language_token_components",component_wrap),(life,"tick",tick_wrap)):
   stack.enter_context(select(obj,name,wrapper))
  if mode!="stock":stack.enter_context(ar.hook(qp,"finish_ordered_residual",finish))
  yield rows
def run(a,emit):
 req(sha(Path(ar.__file__).read_bytes())==SOURCE_SHA,"prior runner changed")
 req(sha(a.prior.read_bytes())==PRIOR_SHA,"prior raw changed")
 prior=list(map(json.loads,a.prior.open()));before={x["case"]:x for x in prior if x["stage"]=="panel"and x["tag"]=="fresh-A"}
 req(len(before)==8 and prior[0]["owner"]==OWNER and prior[-1]["B_started"]is False,"prior exact cohort")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(ar.SEED);np.random.seed(ar.SEED);torch.manual_seed(ar.SEED)
 start=time.monotonic();req(ar.available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<900 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and ar.available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=ar.SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  A,B,U=ar.design();allrows=ar.freeze(core,A+B+U);case={x["key"]:x for x in allrows}
  req(nr.data_sha256(allrows)==nr.data_sha256([dict(x,prompt_ids=tuple(x["prompt_ids"]),response_ids=tuple(x["response_ids"]))for x in prior[0]["cases"]]),"prior exact public inputs")
  pin=nr.digest(core);req(pin==OWNER,"fresh owner not exact prior pre-A");w=nr.data_sha256(core.spiking_language_loop.w_projector)
  emit(dict(stage="start",owner=pin,prior=PRIOR_SHA,source=ar.RUNTIME,keys=KEYS,modes=MODES))
  for mode in MODES:
   for key in KEYS:
    guard();x=case[key];want=list(x["response_ids"])+[ar.EOS];ref=GenerationCase(key,key,x["prompt"],(x["response"],))
    before_tick=int(core.chemistry.tick)
    with core.evaluation_context():
     with observe_source(core,mode)as events,observe(core,want,ids,1)as(ranks,receipts):
      gen=core.pure_neural_generate_response(x["prompt"],max_tokens=5,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native"if mode=="stock"else"consistent")
     end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before_tick,end_tick=end,max_tokens=5,recovery=1,release=True)
     raw=score_raw(ref,gen,eos_token_id=ar.EOS,physical_ticks=end-before_tick,max_tokens=5,expected_vocab_count=50257);raw.update(checked)
    req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before_tick,"fresh owner exact return")
    phys=[e for e in events if e["stage"]=="physical"];req([e["tick"]for e in phys]==list(range(before_tick+1,end+1)),"actual physical capture incomplete")
    if mode=="stock":
     r=before[key];req(raw["decision_ids"]==r["actual"]["decision_ids"]and end-before_tick==r["ticks"]and [(q["score_f32_sha256"],q["feature_sha256"])for q in ranks]==[(q["score_f32_sha256"],q["feature_sha256"])for q in r["ranks"]],"stock pre-A exact raw parity failed")
    emit(dict(stage="case",mode=mode,key=key,prompt=x["prompt"],prompt_ids=x["prompt_ids"],actual=raw,ranks=ranks,receipts=receipts,events=events,owner_after=pin))
  emit(dict(stage="terminal",status="COMPLETE",owner=pin,old_A_acquired=False,semantic_claim=False,cases=len(MODES)*len(KEYS),wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 finally:core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(l);req(written<=200*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e)));raise
if __name__=="__main__":main()
