#!/usr/bin/env python3
"""Independent actual native A-only fallback policy qualification; one immutable arm/process."""
import argparse,contextlib,functools,hashlib,inspect,json,random,resource,sys,time,types
from pathlib import Path
import numpy as np
import acquired_position_runner as ar
import fresh_source_alias_capture as cap
import fallback_source_preservation as fb
FB_SHA="28786270f1a958ac4d1521eeddd736e5717bf6d39921fa55bc0de353d567c7e9"
SEED=2917
WORDS=("fox","owl","horse","tiger")
WORD_IDS=(21831,39610,8223,26241)
MODES=fb.MODES
class ShamUnmatched(RuntimeError):pass
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def design():
 A=[]
 for j,w in enumerate(WORDS):
  for v,p in enumerate((f"A {w} crosses the bridge. Name the animal.",f"The trail sign shows a {w}. Report the animal.",f"Beside the river stands a {w}. Tell which animal.")):
   A.append(dict(key=f"A-{j}-{v}",word=w,variant=v,split="heldout"if v==2 else"train",prompt=p,response=w))
 return A
def schedule(A,wave):
 d={(x["word"],x["variant"]):x for x in A if x["split"]=="train"}
 seq=[d[WORDS[(j+wave+cycle)%4],(cycle+wave)%2]for cycle in range(6)for j in range(4)]
 req(len(seq)==24 and all(sum(x["word"]==w and x["variant"]==v for x in seq)==3 for w in WORDS for v in(0,1)),"actual balanced A schedule")
 return seq
@contextlib.contextmanager
def mode_scope(core,Flat,mode,sham):
 if mode=="stock":yield None
 else:
  fn,h=fb.compiled(Flat,mode,sham.append)
  with ar.hook(core,"compute_clause_attractor_poles",types.MethodType(fn,core)):yield h
def panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,emit,guard):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector)
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rows:
   guard();before=int(core.chemistry.tick);want=list(x["response_ids"])+[ar.EOS];ref=GenerationCase(x["key"],x["key"],x["prompt"],(x["response"],));sham=[]
   with core.evaluation_context(external_backup_cache=cache):
    with mode_scope(core,Flat,mode,sham)as clone_sha,cap.observe_source(core,"stock")as events,observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(x["prompt"],max_tokens=4,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native")
    end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=4,recovery=1,release=True)
    raw=score_raw(ref,gen,eos_token_id=ar.EOS,physical_ticks=end-before,max_tokens=4,expected_vocab_count=50257);raw.update(checked)
   req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before,"same actual owner/W/clock restored")
   exact=raw["decision_ids"]==want and raw["learned_eos"]and raw["eventless_decisions"]==0 and raw["observed_output"].strip()==x["response"]
   phys=[e for e in events if e["stage"]=="physical"];req([e["tick"]for e in phys]==list(range(before+1,end+1)),"full actual tick capture")
   if mode=="sham":
    if not all(r["eligible"]for r in sham):raise ShamUnmatched("unmatched source sham in actual free panel")
   e=dict(stage="panel",tag=tag,mode=mode,key=x["key"],word=x["word"],split=x["split"],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,sham=sham,clone_sha=clone_sha,owner_after=pin)
   emit(e);out[x["key"]]=e
 return out
def anchor(core,cases,baseline,nr):
 # Exact stock-observed baseline only; no stock training/post results are input.
 body=dict(seed=SEED,source=ar.RUNTIME,owner=nr.digest(core),cases=cases,stock_initial=[
   dict(key=k,decision_ids=r["actual"]["decision_ids"],ticks=r["actual"]["physical_ticks"],ranks=[{x:q[x]for x in ("position","prefix","eventful","feature_sha256","score_f32_sha256")}for q in r["ranks"]],receipts=r["receipts"],events=r["events"])for k,r in sorted(baseline.items())])
 return sha(json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()),body
@contextlib.contextmanager
def observe_training(core,Flat,mode,rows,wave,emit,nr,guard):
 import torch
 from ziwago.cognition.language.parts.banks import ReadoutBanks
 ro=core.dendritic_plateau_readout;original_prepare=core._prepare_language_query;original_decoder=core._decoder_query
 original_batch=ro.imprint_response_batch_vectorized;original_imprint=ReadoutBanks._imprint_ca3_pole
 sham=[];preps=[];memory=[];writes=[];batches=[]
 def prepare(prompt,q_raw,*args,**kwargs):
  guard();i=len(preps);req(i<len(rows)and prompt==rows[i]["prompt"],"actual train prompt order/source")
  sh0=len(sham)
  # Observe real preparatory ticks and cleanup only; actual training's ordinary decoder
  # and writer are separately observed by the previous qualified ar.train.
  with cap.observe_source(core,"stock")as events:
   q,poles,out=original_prepare(prompt,q_raw,*args,**kwargs)
  sr=sham[sh0:]
  if mode=="sham"and not all(z["eligible"]for z in sr):
   emit(dict(stage="sham_unmatched",wave=wave,lesson=i,key=rows[i]["key"],actual=sr));raise ShamUnmatched("unmatched source sham during actual train preparation")
  d=dict(stage="train_query",mode=mode,wave=wave,lesson=i,key=rows[i]["key"],source_ids=rows[i]["prompt_ids"],q_raw=cap.tensor(q_raw),q=cap.tensor(q),poles=[cap.tensor(z)for z in poles],indices=list(core.last_selected_ca3_pole_indices),resonances=list(core.last_selected_ca3_pole_resonances),events=events,sham=sr)
  preps.append(d);emit(d);return q,poles,out
 def decoder(q,poles):
  caller=inspect.currentframe().f_back;result=original_decoder(q,poles)
  if caller.f_code.co_name=="_train_wave_with_neuromodulator_reward" and caller.f_lineno==4387:
   req(len(memory)<len(preps),"memory q without actual source query");memory.append(result.detach().clone())
  return result
 def batch(items,auxiliary_logits=None,memory_query_vecs=None):
  req(len(items)==len(rows)==len(preps)==len(memory)and memory_query_vecs is not None and len(memory_query_vecs)==len(rows),"actual dendritic batch source inventory")
  for i,(query,rvec,target,mod,s,r) in enumerate(items):
   req(torch.equal(memory_query_vecs[i],memory[i])and torch.equal(query,memory[i])and list(target)==list(rows[i]["response_ids"])+[ar.EOS],"native memory query/teacher batch join")
  batches.append(len(items));return original_batch(items,auxiliary_logits=auxiliary_logits,memory_query_vecs=memory_query_vecs)
 def imprint(readout,query,stimulus_ids,response_content_ids,f_mod):
  i=len(writes);req(readout is ro and i<len(rows)and len(batches)==1,"foreign/extra CA3 writer")
  # Source IDs are observed from actual native writer; labels are training-only.
  req(list(response_content_ids)==list(rows[i]["response_ids"])and torch.allclose(query,torch.nn.functional.normalize(memory[i],dim=0),atol=1e-7,rtol=0),"actual write/source join")
  n=int(ro.w_ca3_attractors.shape[0]);before=nr.data_sha256(ro.w_ca3_attractors)
  if n:
   sims=ro.w_ca3_attractors@query;old_i=int(sims.argmax());old_cos=float(sims[old_i]);old_pole=cap.tensor(ro.w_ca3_attractors[old_i]);old_sdr=cap.tensor(ro.w_ca3_sdr[old_i])
  else:old_i=None;old_cos=None;old_pole=None;old_sdr=None
  idx=original_imprint(readout,query,stimulus_ids,response_content_ids,f_mod);after_n=int(ro.w_ca3_attractors.shape[0]);req(type(idx)is int and 0<=idx<after_n and after_n in(n,n+1),"actual CA3 write identity")
  d=dict(stage="ca3_write",mode=mode,wave=wave,lesson=i,key=rows[i]["key"],stimulus_ids=list(stimulus_ids),response_content_ids=list(response_content_ids),q=cap.tensor(query),n_before=n,n_after=after_n,selected=idx,old_candidate=old_i,old_cosine=old_cos,old_candidate_pole=old_pole,old_candidate_sdr=old_sdr,pole_after=cap.tensor(ro.w_ca3_attractors[idx]),sdr_after=cap.tensor(ro.w_ca3_sdr[idx]),salience_after=float(ro.w_ca3_salience[idx]),bank_before=before,bank_after=nr.data_sha256(ro.w_ca3_attractors),gain=float(f_mod))
  writes.append(d);emit(d);return idx
 with mode_scope(core,Flat,mode,sham)as clone_sha,contextlib.ExitStack()as stack:
  stack.enter_context(ar.hook(core,"_prepare_language_query",functools.wraps(original_prepare)(prepare)))
  stack.enter_context(ar.hook(core,"_decoder_query",functools.wraps(original_decoder)(decoder)))
  stack.enter_context(ar.hook(ro,"imprint_response_batch_vectorized",functools.wraps(original_batch)(batch)))
  stack.enter_context(ar.hook(ReadoutBanks,"_imprint_ca3_pole",staticmethod(functools.wraps(original_imprint)(imprint))))
  yield
 req(len(preps)==len(memory)==len(writes)==len(rows)and batches==[len(rows)],"actual query/CA3 writer complete")
 emit(dict(stage="wave_source_summary",wave=wave,mode=mode,clone_sha=clone_sha,preps=len(preps),memory=len(memory),writes=len(writes),new=sum(d["n_after"]>d["n_before"]for d in writes),merged=sum(d["n_after"]==d["n_before"]for d in writes),final_poles=int(ro.w_ca3_attractors.shape[0]),trace_statuses=[ro.episode_trace_status(i)for i in range(int(ro.w_ca3_attractors.shape[0]))]))
def run(a,emit):
 req(sha(Path(fb.__file__).read_bytes())==FB_SHA and sha(Path(cap.__file__).read_bytes())==fb.CAP_SHA and sha(Path(ar.__file__).read_bytes())==cap.SOURCE_SHA,"source helpers changed")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(ar.available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and ar.available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  A=ar.freeze(core,design());req(all(tuple(x["response_ids"])==(WORD_IDS[WORDS.index(x["word"])],)for x in A),"fixed exact public BPE words")
  lex=[x for x in A if x["variant"]in(0,2)];pin=nr.digest(core)
  emit(dict(stage="start",seed=SEED,mode=a.mode,owner=pin,source=ar.RUNTIME,cases=A,fixed_waves=3,expected_ticks=720))
  base=panel(core,Flat,lex,ids,nr,observe,GenerationCase,score_raw,"stock-initial","stock",emit,guard)
  ah,body=anchor(core,A,base,nr);emit(dict(stage="initial_anchor",sha256=ah,body=body))
  if a.mode!="stock":req(ah==a.stock_anchor_sha,"actual pristine stock initial anchor mismatch")
  pre=base if a.mode=="stock"else panel(core,Flat,lex,ids,nr,observe,GenerationCase,score_raw,"mode-initial",a.mode,emit,guard)
  req(nr.digest(core)==pin,"before-training pristine restore")
  held=[x["key"]for x in lex if x["split"]=="heldout"]
  if not all(pre[k]["exact"]is False and pre[k]["ranks"]and pre[k]["ranks"][0]["eventful"]for k in held):
   emit(dict(stage="terminal",status="NOT_ACCEPTED",reason="heldout not genuinely eventful wrong prior",training_started=False,release_permitted=False));return
  for wave in range(1,4):
   guard();rows=schedule(A,wave);scope=ar.PositionScope(core.spiking_language_loop,"stock_observe")
   with observe_training(core,Flat,a.mode,rows,wave,emit,nr,guard):
    t=ar.train(core,Pair,rows,wave,scope,emit,guard)
   req(t["physical_ticks"]==240,"fixed actual native training clock")
  learned=panel(core,Flat,lex,ids,nr,observe,GenerationCase,score_raw,"post-A",a.mode,emit,guard)
  a8=all(r["exact"]for r in learned.values())
  emit(dict(stage="terminal",status="COMPLETE",strict_A8=a8,newly_correct_heldout=sum(learned[k]["exact"]for k in held),train_exact=sum(r["exact"]for r in learned.values()if r["split"]=="train"),per_word={w:sum(r["exact"]for r in learned.values()if r["word"]==w)for w in WORDS},final_owner=nr.digest(core),B_started=False,release_permitted=False,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 finally:core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--stock-anchor-sha");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 req((a.mode=="stock"and a.stock_anchor_sha is None)or(a.mode!="stock"and isinstance(a.stock_anchor_sha,str)and len(a.stock_anchor_sha)==64),"actual initial-only stock anchor required")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(l);req(written<=250*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except ShamUnmatched as e:emit(dict(stage="terminal",status="NOT_ACCEPTED",reason=str(e),B_started=False,release_permitted=False))
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
