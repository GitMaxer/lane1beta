"""Prospective G11: literal source CA3 allocation and actual onset-cue transport.

No native source edits, output/teacher routing, external readout fit, or SWR override.
A visible-color cohort is a source identity/known attribute test, not hidden knowledge.
"""
from __future__ import annotations
import argparse,contextlib,functools,hashlib,json,math,random,re,resource,threading,time
from pathlib import Path
import numpy as np
import run_native as rn
from source_panel import Source
from relation_gate import Gate,BankView,ReadoutMath,TELEMETRY
from address_provenance import AddressProvenance
import relation_gate,source_panel,address_provenance,provenance

SEEDS=(4013,4019,4027)
ARMS=("stock","key_only","source_cue","common_cue_sham")
ANGLE=.35
EOS=50256
PINS={
 rn:"ab09828fdde658a031354511bfb8412e8536752d74ac384cc00cf6d7e04fd384",
 rn.ar:"41c153964f1025b85fb661b6aa7a5269b21b9b73dca6ce9f7592c9e451d09ca8",
 rn.cap:"c3c58daa8072b09de0bd7da19b6af00e2e888caf2a8c876b1e8cafc8ac4f5457",
 rn.a2917:"11904658a9b5e9f6a2d7a4be58715ea1b33e4cba5a23658514146f09d408d577",
 relation_gate:"c675914fe215b7412ff91122a450fc3754947f72ad980624511d59cdcea497f8",
 source_panel:"e94640c8bc973a95098e34aea8103956eb756a364cf3d2963e1826150b155bfc",
 address_provenance:"4e9f8587b03a392f5951e8b299c093707291c49f2e7ca902bc2066fb9b13a612",
 provenance:"078fef22056f952ea92c7470ae01ec4ddf0b143c3e94419bf08c5e273647078a",
}
PATTERNS=tuple(re.compile(x)for x in (
 rb"The card is (?P<attribute>[a-z]{2,16})\. Report its color\.",
 rb"A (?P<attribute>[a-z]{2,16}) lamp glows\. Name the color\.",
 rb"A (?P<attribute>[a-z]{2,16}) scarf lies here\. Tell its color\.",
))
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()

def literal(raw):
 # Deliberately finite observed syntax. The source attribute, not teacher
 # outcome, enters this function. Do not call with target/prefix/logits.
 for i,p in enumerate(PATTERNS):
  m=p.fullmatch(raw)
  if m:return (("observed_color_attribute",m.group("attribute").decode("ascii")),m.span("attribute"),i)
 return None
def source_key(s):
 z=literal(s.raw)
 return None if z is None else z[0]

def anchor(key):
 # Fixed target-blind source identity direction. SHA stream -> exact sign bits;
 # no training/calibration/held output. This is not a learned semantic atlas.
 b=hashlib.sha256(json.dumps(key,separators=(",",":"),ensure_ascii=True).encode()).digest()
 u=np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:64].astype(np.float64)
 return (2*u-1)/8
def transport(q,key,mode):
 import torch
 req(mode in ARMS and q.device.type=="cpu" and q.dtype==torch.float32 and q.shape==(64,)and bool(torch.isfinite(q).all()),"actual CPU native64")
 if mode in ("stock","key_only"):return q,dict(status="stock_or_key_only",angle=0.)
 a=q.detach().numpy().astype(np.float64);n=float(np.linalg.norm(a))
 if n<=1e-12:return q,dict(status="zero_no_cue",angle=0.)
 u=a/n;d=anchor(key if mode=="source_cue" else ("observed_color_role_only","all_sources"))
 t=d-(d@u)*u;tn=float(np.linalg.norm(t))
 req(tn>1e-8,"degenerate actual source/sham tangent")
 y=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t/tn)).astype(np.float32)
 z=y.astype(np.float64);nn=float(np.linalg.norm(z));angle=math.acos(float(np.clip((z@u)/nn,-1,1)))
 req(abs(nn/n-1)<2e-6 and abs(angle-ANGLE)<2e-6,"equal actual sensory norm and angle")
 return torch.from_numpy(y),dict(status="transported",angle=angle,norm_before=n,norm_after=nn,anchor_sha=sha(d.tobytes()))

def empty_cleanup(ro,q,*args,**kw):
 # Use the actual stock no-bank route on a detached empty view. No unknown
 # key can borrow a foreign previously admitted pole. No fabricated event.
 sub=BankView(ro,[])
 out=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,q,*args,**kw)
 req(not out[1] and sub.last_top_pole_idx==-1 and sub.last_ca3_no_match,"native empty eligible-bank refusal")
 for f in TELEMETRY:setattr(ro,f,getattr(sub,f))
 return out

def qualified_cleanup(gate,q,mode,emit,*args,**kw):
 req(gate.active is not None,"actual current source before cleanup")
 gate.check();s,k,_=gate.active
 req(k==source_key(s)and k is not None,"exact source witness")
 x,m=transport(q,k,mode)
 emit(dict(stage="source_transport",source=s.source_id,mode=mode,input=rn.cap.tensor(q),delivered=rn.cap.tensor(x),**m))
 return x

def verify_pins():
 req(all(sha(Path(m.__file__).read_bytes())==v for m,v in PINS.items()),"frozen helper sources")
 A=rn.ar.design()[0];req(len(A)==12 and len({r["prompt"]for r in A})==12,"fixed A inventory")
 for x in A:req(literal(x["prompt"].encode())is not None,"finite source-only grammar")
 return A

def sources_for(A):
 out=[]
 for r in A:
  p=r["prompt"].encode();z=literal(p)
  req(z is not None and z[2]==r["variant"],"literal exact template")
  out.append(Source(r["key"],0,p,r["split"],"A",z[2]))
 return out

def source_bpe(core,s):
 from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
 ids=tuple(core.encode_text(s.prompt))
 pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids]
 req(b"".join(pieces)==b" "+s.raw,"actual public BPE raw bytes")
 k,(a,b),i=literal(s.raw)
 n=0;hits=[]
 for j,p in enumerate(pieces):
  if n<b+1 and n+len(p)>a+1:hits.append(j)
  n+=len(p)
 req(hits,"actual source attribute BPE overlap")
 return ids,dict(span=(a,b),literal=s.raw[a:b].decode(),sites=hits,ids=[ids[j]for j in hits],template=i,role=k[0])

def witnessed_apical(ap,original,q):
 import torch
 if ap is None:return original(q),"stock"
 row=ap.valid()
 if not ap.active_token or row is None:return None,"no_current_source_row_witness"
 if not bool(getattr(ap.core,"apical_feedback_enabled",False)):return None,"native_apical_disabled"
 if q.dtype!=ap.ro.w_ca3_attractors.dtype or q.device!=ap.ro.w_ca3_attractors.device or q.shape!=ap.prepared.shape or not bool(torch.isfinite(q).all()):return None,"invalid_native_query"
 norm=torch.nn.functional.normalize(q.detach().float(),dim=0);score=float((ap.ro.w_ca3_attractors[row:row+1]@norm)[0]);threshold=float(ap.ro.apical_min_resonance)
 if not math.isfinite(score)or not math.isfinite(threshold)or score<threshold+1e-6:return None,"native_apical_threshold_refused"
 x=ap.apical(original,q);req(x is not None and x.get("pole_idx")==row,"valid witness must return actual selected source row")
 return x,"native_selected_source_row"

@contextlib.contextmanager
def source_scope(core,gate,sources,mode,emit,training):
 ro=core.dendritic_plateau_readout;lookup={s.prompt:s for s in sources}
 oldprep=core._prepare_language_query;oldcleanup=ro.clean_up_stimulus_in_ca3_attractor
 oldtele=core._record_pole_telemetry_from_vectors;oldtoken=core._language_token_components
 oldap=core._language_apical_context;oldcue=core._language_apical_cue
 ap=None;seen=0
 def close():
  nonlocal ap
  if ap is not None:
   ap.selected=None;ap.prepared=None;ap.witness.close();ap.closed=True;ap.thread=None;ap=None
 def qualified(q,*a,**kw):
  x=qualified_cleanup(gate,q,mode,emit,*a,**kw)
  if mode!="stock" and not any(gate.active[1] in r for r in gate.rows):
   out=empty_cleanup(ro,x,*a,**kw)
   emit(dict(stage="relation_read",source=gate.active[0].source_id,eligible=0,authority=False,fallback=False,selected=-1,empty_source_bank=True))
   return out
  return oldcleanup(x,*a,**kw)
 @functools.wraps(oldcleanup)
 def cleanup(q,*a,**kw):
  if gate.active is None:return oldcleanup(q,*a,**kw)
  if mode=="stock":return oldcleanup(q,*a,**kw)
  return ap.cleanup(qualified,q,*a,**kw)
 @functools.wraps(oldtele)
 def telemetry(vs,res):
  if ap is None:return oldtele(vs,res)
  out=ap.telemetry(oldtele,vs,res)
  # A fallback vector may coincide with a foreign row. Preserve physical
  # vector and native no-match semantics, do not report an invented address.
  if len(vs)==1 and ap.witness.selected_row(vs[0]) is None and core.last_selected_ca3_pole_indices:
   old=list(core.last_selected_ca3_pole_indices);core.last_selected_ca3_pole_indices=[-1];core.last_selected_ca3_pole_saliences=[1.]
   emit(dict(stage="unwitnessed_row_telemetry_refused",stock_indices=old))
  return out
 @functools.wraps(oldtoken)
 def token(q,*a,**kw):
  return oldtoken(q,*a,**kw)if ap is None else ap.token(oldtoken,q,*a,**kw)
 @functools.wraps(oldap)
 def apical(q):
  out,reason=witnessed_apical(ap,oldap,q)
  emit(dict(stage="actual_apical_context",reason=reason,row=None if out is None else out.get("pole_idx"),status=None if out is None else out.get("trace_status"),query_sha=sha(q.detach().cpu().contiguous().numpy().tobytes())))
  return out
 @functools.wraps(oldcue)
 def cue(ctx,pos):
  out=oldcue(ctx,pos)
  emit(dict(stage="actual_apical_cue",position=pos,row=ctx.get("pole_idx"),status=ctx.get("trace_status"),cue=None if out is None else rn.cap.tensor(out)))
  return out
 @functools.wraps(oldprep)
 def prepare(prompt,q_raw,*a,**kw):
  nonlocal ap,seen
  close();s=lookup.get(prompt)
  req(s is not None and prompt.encode()==s.raw and (not training or s.split=="train"),"exact current source literal")
  ids,w=source_bpe(core,s)
  event=dict(stage="hmce_begin",source=s.source_id,split=s.split,train=training,raw_sha=s.digest,prompt_ids=list(ids),source_witness=w)
  gate.source_event(event);emit(event);seen+=1
  if mode!="stock":
   ap=AddressProvenance(core,s.digest,emit,enable_apical=True)
   ap.thread=threading.get_ident()
  try:
   result=oldprep(prompt,q_raw,*a,**kw)
   req(len(result[1])==1,"one actual lexical pole only; unqualified multipole")
   if ap is not None:ap.prepare_result(result)
   emit(dict(stage="prepared_native_cue",source=s.source_id,actual=rn.cap.tensor(result[0]),selected_row=None if ap is None else ap.valid(),mode=mode))
   return result
  finally:gate.source_event(dict(stage="hmce_selected",source=s.source_id))
 try:
  with contextlib.ExitStack()as stack:
   for obj,n,f in ((core,"_prepare_language_query",prepare),(ro,"clean_up_stimulus_in_ca3_attractor",cleanup),(core,"_record_pole_telemetry_from_vectors",telemetry),(core,"_language_token_components",token),(core,"_language_apical_context",apical),(core,"_language_apical_cue",cue)):
    stack.enter_context(rn.ar.hook(obj,n,f))
   yield
  req(seen>0,"actual source observed")
 finally:close()

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,gate,sources,emit,guard,*,wrapped=True):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest()
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rows:
   guard();want=list(x["response_ids"])+[EOS];ref=GenerationCase(x["key"],x["key"],x["prompt"],(x["response"],));geo=[]
   with core.evaluation_context(external_backup_cache=cache):
    with (gate.scope() if wrapped else contextlib.nullcontext()),(source_scope(core,gate,sources,mode,geo.append,False) if wrapped else contextlib.nullcontext()),rn.cap.observe_source(core,"stock")as events,observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(x["prompt"],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native",enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True)
    raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,"exact read-only owner and row restore")
   exact=raw["decision_ids"]==want and raw["learned_eos"]and raw["eventless_decisions"]==0 and raw["observed_output"].strip()==x["response"]
   row=dict(stage="panel",tag=tag,mode=mode,key=x["key"],split=x["split"],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=geo,owner_after=pin,W_after=w,sidecar_after=side)
   emit(row);out[x["key"]]=row
 return out

def summarize(rows,post,pre):
 held=[x["key"]for x in rows if x["split"]=="heldout"];train=[x["key"]for x in rows if x["split"]=="train"]
 def jointly(variant):return all(post[f"A-{j}-{variant}"]["exact"]for j in (0,1))
 def first(k):return bool(post[k]["ranks"]and post[k]["ranks"][0]["eventful"])
 return dict(train_exact=sum(post[k]["exact"]for k in train),held_exact=sum(post[k]["exact"]for k in held),
  held_newly_eventful_correct=sum(post[k]["exact"]and not pre[k]["exact"]and bool(pre[k]["ranks"]and pre[k]["ranks"][0]["eventful"])for k in held),
  first_eventful=sum(first(k)for k in post),red_tan_train_pair=jointly(0),red_tan_held_pair=jointly(2),
  first_pair_score_distinct=[(post[f"A-0-{v}"]["ranks"][0]["score_f32_sha256"]!=post[f"A-1-{v}"]["ranks"][0]["score_f32_sha256"]) if first(f"A-0-{v}") and first(f"A-1-{v}") else None for v in (0,2)])

def run(a,emit):
 A0=verify_pins()
 req(a.seed in SEEDS,"declared independent seed")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 start=time.monotonic();req(rn.ar.available()>=5033165,"bounded native start")
 def guard():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,"bounded disposable native scope")
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  A=rn.ar.freeze(core,A0);S=sources_for(A);rows=[r for r in A if r["variant"]in(0,2)]
  for s in S:source_bpe(core,s)
  owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);snap=core.export_runtime_state();sp=nr.data_sha256(snap);tick=int(core.chemistry.tick);tstate=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
  req(len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and tick==0 and getattr(core,"ca3_contrast_memory",None)is None,"fresh native owner without alternate contrast memory")
  def restore():
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
   req(nr.digest(core)==owner and nr.data_sha256(snap)==sp and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick,"exact pristine owner restoration")
  emit(dict(stage="start",seed=a.seed,runtime=rn.ar.RUNTIME,pins={m.__name__:v for m,v in PINS.items()},cases=A,arms=ARMS,owner=owner,W=W,angle=ANGLE,dose_tolerance=.05))
  allarms={}
  for mode in ARMS:
   guard();restore();log=lambda r:emit(dict(r,arm=mode));gate=Gate(core,S,"stock"if mode=="stock"else"keyed",log,capacity=32,key_fn=source_key,parse_fn=literal)
   bare=panel(core,rows[:2],ids,nr,observe,GenerationCase,score_raw,"stock-bare",mode,gate,S,log,guard,wrapped=False)if mode=="stock"else None
   pre=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"pre",mode,gate,S,log,guard)
   if bare is not None:
    for k in bare:
     for field in ("actual","ranks","receipts","events"):
      req(bare[k][field]==pre[k][field],"exact stock wrapper parity "+field)
    log(dict(stage="stock_wrapper_parity",status="PASS",cases=2))
   doses=[]
   try:
    for wave in (1,2,3):
     schedule=rn.ar.lexical_schedule(A,wave);scope=rn.ar.PositionScope(core.spiking_language_loop,"stock_observe")
     with gate.scope([r["key"]for r in schedule]),source_scope(core,gate,S,mode,log,True),rn.a2917.observe_training(core,Flat,"stock",schedule,wave,log,nr,guard):
      t=rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
     req(t["physical_ticks"]==240,"fixed actual native teacher clock")
     doses.append(dict(physical_ticks=t["physical_ticks"],scored=t["scored"],eventless=t["eventless"],actual_W_applied_norm_sum=sum(float(r["w_applied"])for r in scope.rows),actual_mesh_vector_encoder_applied_norm_sum=sum(float(r["actual_applied_norm"])for r in scope.rows),actual_temporal_applied_norm_sum=sum(float(r["temporal_applied"])for r in scope.rows),actual_mesh_applied_norm_sum=sum(float(r["mesh_applied"])for r in scope.rows)))
    post=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"post",mode,gate,S,log,guard)
    sm=summarize(rows,post,pre);total=sum(d["actual_W_applied_norm_sum"]for d in doses)
    allarms[mode]=dict(summary=sm,total_W_path=total)
    ro=core.dendritic_plateau_readout
    log(dict(stage="arm_terminal",status="COMPLETE",summary=sm,doses=doses,total_W_path=total,rows=len(gate.rows),row_keys=[sorted(map(repr,r))for r in gate.rows],row_poles=[rn.cap.tensor(q)for q in ro.w_ca3_attractors],trace_statuses=[ro.episode_trace_status(i)for i in range(len(gate.rows))],owner=nr.digest(core)))
   finally:restore()
  c=allarms["source_cue"]["total_W_path"];s=allarms["common_cue_sham"]["total_W_path"];dose_matched=max(c,s)>0 and abs(c-s)<=.05*max(c,s)
  emit(dict(stage="terminal",status="COMPLETE",arms=allarms,actual_W_path_matched=dose_matched,same_owner=nr.digest(core)==owner,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
 finally:core.close()

if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path);p.add_argument("--assets",type=Path);p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--out",type=Path);p.add_argument("--verify-only",action="store_true");a=p.parse_args()
 if a.verify_only:print("SOURCE_AND_INVENTORY_OK",len(verify_pins()),SEEDS,ARMS)
 else:
  req(a.repo is not None and a.assets is not None and a.seed is not None and a.out is not None,"explicit prospective run")
  written=0
  with a.out.open("x")as f:
   def emit(r):
    global written
    line=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(line.encode());req(written<=768*1024**2,"bounded log");f.write(line);f.flush()
   try:run(a,emit)
   except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
