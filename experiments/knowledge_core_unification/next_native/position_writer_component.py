#!/usr/bin/env python3
"""Actual current Coincidence SLL writer seam qualification. Synthetic teacher; no lexical acquisition."""
import argparse,contextlib,hashlib,json,math,resource,sys,time
from pathlib import Path
import numpy as np
from position_writer_guard import PositionScope,cap_from_acquisition,matched_onset_eos,SOURCE_SHA,RUNTIME,EOS
SEED=2903;WIDTH=128;TICKS=8;TARGETS=(123,456,EOS);LESSON="component-synthetic-001";GAIN=10.;MAIN="c6e3abbd86e6c25e02516b6f3d1fc92c2b45c5b7"
def require(v,m):
 if not v:raise RuntimeError(m)
def avail():
 with open("/proc/meminfo")as f:return int(next(x for x in f if x.startswith("MemAvailable:")).split()[1])
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);a=ap.parse_args();repo=a.repo.resolve();sys.path.insert(0,str(repo))
 import torch
 from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
 from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
 from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
 from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
 require(runtime_source_sha256()==RUNTIME and Path(sys.modules["ziwago"].__file__).resolve()==(repo/"ziwago/__init__.py").resolve(),"exact current source")
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED)
 start=time.monotonic();require(avail()>=5033165,"resource start")
 def guard():require(time.monotonic()-start<180 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1258291 and avail()>=1572864,"bounded component")
 m=SparselyGatedCorticalMoE(2,WIDTH,64);loop=CoincidenceLanguageLoop(m,seed=SEED,collect_telemetry=False);ids=list(range(50257));loop.ensure_tokens(ids)
 require(loop.token_ids==ids and loop.total_updates==0 and loop.requires_prediction_credit,"full native coincidence initial owner")
 ms=m.export_state_dict();ls=loop.export_state_dict();rng=torch.get_rng_state().clone()
 mspin=data_sha256(ms);lspin=data_sha256(ls)
 def state():return data_sha256({"moe":m.export_state_dict(reuse_tensors=True),"sll":loop.export_state_dict(reuse_tensors=True),"rng":torch.get_rng_state()})
 initial=state()
 def restore():
  require_quiescent_prediction_credit(loop,"component writer restore")
  m.load_state_dict(ms,remove_missing_attributes=True);loop.load_state_dict(ls,remove_missing_attributes=True);torch.set_rng_state(rng)
  require(state()==initial and data_sha256(ms)==mspin and data_sha256(ls)==lspin,"exact same initial component restore")
 g=np.random.default_rng(SEED+51);A,_=np.linalg.qr(g.standard_normal((64,3)));xs=[torch.from_numpy(A[:,i].astype(np.float32).copy())*GAIN for i in range(3)]
 def pack(t):
  a=t.detach().cpu().contiguous().numpy();require(np.isfinite(a).all(),"finite observation");return {"shape":list(a.shape),"dtype":str(a.dtype),"sha256":hashlib.sha256(a.tobytes()).hexdigest(),"values":a.tolist() if a.size<=2048 else None}
 def run(mode,cap=None):
  guard();restore();records=[];scope=None if mode=="native_original"else PositionScope(loop,mode,cap)
  try:
   with contextlib.nullcontext()if scope is None else scope:
    for pos,target in enumerate(TARGETS):
     frames=[];x=xs[pos]
     for t in range(pos*TICKS+1,(pos+1)*TICKS+1):
      ctx={"tick":t,"zone_atp":torch.ones(2),"zone_ado":torch.zeros(2),"p_release":1.,"da_phasic":.2,"is_sleep_tick":False,"learning_enabled":True}
      with torch.no_grad():out=m.step(x,learn=False,organism_context=ctx,capture_mesh_eligibility=True,require_contiguous_mesh_clock=True)
      require(m.global_clock_tick==t and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==t,"actual physical clock")
      frames.extend(out.zone_event_frames)
     out.zone_event_frames=tuple(frames);out.language_onset=(pos==0) # explicit synthetic component teacher position
     w0=data_sha256(loop.w_projector);e0=data_sha256(loop.mesh_vector_encoder)
     with torch.no_grad():
      scores=loop.predict(out,loop.token_ids);read=loop.decoder_input(loop.last_features);require(torch.equal(scores,(read.to(loop.w_projector)@loop.w_projector).to(scores))and scores.shape==(50257,)and bool(torch.isfinite(scores).all()),"full native FP32 score")
      event=bool(loop.last_spike_nonzero);gold=scores[target]
      margin=float(gold-torch.cat((scores[:target],scores[target+1:])).max())if event else None
      rec={"position":pos,"target":target,"actual_ticks":[f.tick_id for f in frames],"frame_sha":[data_sha256((f.mesh_activity,f.mesh_final_source,f.spikes_by_zone))for f in frames],"input":pack(x),"feature":pack(read),"scores":pack(scores),"eventful":event,"target_margin":margin,"w_before":w0,"encoder_before":e0}
      if scope is None:r=loop.learn(out,target,loop.token_ids,task_modulation=1.,modulators={"ach":.5,"da_phasic":.2})
      else:
       with scope.teacher(out,target,pos,LESSON,1.):
        r=loop.learn(out,target,loop.token_ids,task_modulation=1.,modulators={"ach":.5,"da_phasic":.2});scope.result(r)
     require_quiescent_prediction_credit(loop,"actual teacher credit consumed")
     rec.update(native_result=r,w_after=data_sha256(loop.w_projector),encoder_after=data_sha256(loop.mesh_vector_encoder));records.append(rec)
   end=state();rr=scope.rows if scope else []
   print("ARM",mode,"scored",sum(r["native_result"]["loss_status"]=="scored"for r in records),"writer",sum(r["encoder_before"]!=r["encoder_after"]for r in records),flush=True)
   return {"mode":mode,"cap":cap,"rows":records,"writer_receipts":rr,"state_before":initial,"state_after":end,"patched_sha":scope.patched_sha if scope else None}
  finally:restore()
 original=run("native_original");stock=run("stock_observe")
 require(original["rows"]==stock["rows"]and original["state_after"]==stock["state_after"],"OFF native clone parity")
 arms=[original,stock]
 try:cap=cap_from_acquisition(stock["writer_receipts"]);reason=None
 except ValueError as e:cap=None;reason=str(e)
 for mode in(("onset_matched","eos_matched","content_only","freeze")if cap is not None else()):
  arms.append(run(mode,cap if mode in("onset_matched","eos_matched")else None))
 match=matched_onset_eos(arms[2]["writer_receipts"],arms[3]["writer_receipts"],[LESSON],cap)if cap is not None else{"matched":False,"reason":reason}
 payload={"schema":"native-position-writer-component-v1","source":{"reference":MAIN,"runtime":RUNTIME,"learn_token_sha256":SOURCE_SHA},"scope":"synthetic native component only, not acquired language/Flat","seed":SEED,"width":WIDTH,"full_vocab":50257,"fixed_ticks_per_position":TICKS,"targets":TARGETS,"initial_owner":initial,"cap":cap,"off_exact":True,"arms":arms,"direct_budget_match":match,"terminal":{"status":"PASS"if cap is not None else"NOT_ACCEPTED","restore":state()==initial,"physical_ticks":len(arms)*len(TARGETS)*TICKS,"seconds":time.monotonic()-start,"rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
 raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
 import base64,zlib
 print("RESULT",hashlib.sha256(raw).hexdigest(),len(raw));print("RAW_ZLIB_BASE64",base64.b64encode(zlib.compress(raw,9)).decode());print("TERMINAL",json.dumps(payload["terminal"],sort_keys=True),flush=True)
if __name__=="__main__":main()
