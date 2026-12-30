#!/usr/bin/env python3
"""Prospective fresh acquired lexical owner -> matched onset/EOS local writer qualification.
Requires exact public GPT-2 BPE, current pinned runtime. No checkpoint, no default change.
"""
import argparse,base64,contextlib,hashlib,inspect,json,math,random,resource,sys,textwrap,time
from pathlib import Path
import numpy as np
import position_writer_guard as guard_module
from position_writer_guard import PositionScope,cap_from_acquisition,matched_onset_eos,compile_writer,RUNTIME,EOS
MAIN="c6e3abbd86e6c25e02516b6f3d1fc92c2b45c5b7";SEED=2903
OBSERVER_SHA="19dd82068a4cc379401b4d5edc883e6cf02bd1cbc2100eea79d69634529128fe"
ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
WORDS=("tan","red","blue","pink")
ARMS=("stock_observe","onset_matched","eos_matched","content_only","freeze")
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def available():
 with open("/proc/meminfo")as f:return int(next(x for x in f if x.startswith("MemAvailable:")).split()[1])
@contextlib.contextmanager
def hook(obj,name,fn):
 had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
 try:yield
 finally:
  if had:setattr(obj,name,old)
  else:delattr(obj,name)
def source(repo,assets):
 require(sha(Path(guard_module.__file__).read_bytes())=="60ce20d29266993d3133e335f42675bbfe09d52ebc6fa2b4efb6d82cd8a3ee05","exact position writer guard")
 for f,s in ASSETS.items():
  p=assets/"data"/"gpt2"/f;require(p.is_file()and sha(p.read_bytes())==s,"missing/unverified public GPT-2 BPE "+f)
 sys.path.insert(0,str(repo))
 import torch
 from ziwago.organism.trainer_handoff import runtime_source_sha256
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 from ziwago.app.data import TokenizedDialogPair
 from ziwago.evaluation.native_generation_probe import GenerationCase,score_raw_generation
 from tools.probes import native_full_vocab_retention as nr
 require(runtime_source_sha256()==RUNTIME and Path(sys.modules["ziwago"].__file__).resolve()==(repo/"ziwago/__init__.py").resolve(),"exact current runtime")
 require(nr.LOCAL_ASSET_SHA==ASSETS and nr.VOCAB_SIZE==50257,"exact public native asset/vocab contract")
 compile_writer(None)
 # Exact original independent native observer, only target scoring reference widened to actual declared response IDs.
 s=textwrap.dedent(inspect.getsource(nr.observe_rank));require(sha(s.encode())==OBSERVER_SHA,"unreviewed native observer")
 needle="def observe_rank(core,case,ids,recovery):";n2="expected=[case.target,core.eos_token_id]"
 require(s.count(needle)==s.count(n2)==1,"observer seam")
 s=s.replace(needle,"def observe_rank(core,expected_ids,ids,recovery):").replace(n2,"expected=list(expected_ids)")
 n3="rows.append(row)";require(s.count(n3)==1,"observer row seam")
 s=s.replace(n3,"row.update(_position_score_observation(core,logits,target,event)); rows.append(row)")
 def score_info(core,logits,target,event):
  loop=core.spiking_language_loop;read=loop.decoder_input(loop.last_features)
  if event:
   direct=(read.to(loop.w_projector)@loop.w_projector).to(logits);require(torch.allclose(direct,logits,atol=2e-6,rtol=2e-6),"actual linear native readout")
   err=float((direct-logits).abs().max())
  else:err=None
  arr=logits.detach().cpu().contiguous().numpy();require(arr.dtype==np.float32 and arr.shape==(50257,)and np.isfinite(arr).all(),"actual full score")
  b=arr.tobytes()
  return {"native_linear_max_abs_error":err,"score_f32_sha256":sha(b),"score_f32_b64":base64.b64encode(b).decode(),"target_eos_margin":float(logits[target]-logits[core.eos_token_id])if event and target is not None and target!=core.eos_token_id else None}
 ns=dict(nr.observe_rank.__wrapped__.__globals__ if hasattr(nr.observe_rank,"__wrapped__")else nr.observe_rank.__globals__,_position_score_observation=score_info)
 # inspect.getsource on contextmanager wrapper retrieves original generated source; imports resolved from original probe module.
 ns.update(vars(nr));ns["_position_score_observation"]=score_info
 exec(compile(s,"<exact native variable response rank observer>","exec"),ns)
 return torch,Flat,TokenizedDialogPair,GenerationCase,score_raw_generation,nr,ns["observe_rank"]
def design():
 A=[]
 for j,w in enumerate(WORDS):
  for v,p in enumerate((f"The card is {w}. Report its color.",f"A {w} lamp glows. Name the color.",f"A {w} scarf lies here. Tell its color.")):
   A.append({"key":f"A-{j}-{v}","word":w,"variant":v,"split":"heldout"if v==2 else"train","prompt":p,"response":w})
 B=[]
 for n in(1,2,3):
  for j in range(4):
   seq=[WORDS[(j+k)%4]for k in range(n)];answer=" ".join(seq)
   p=f"A list shows {', '.join(seq)}. Repeat the listed colors in order."
   q=f"In order, colors appear as {' then '.join(seq)}. Give that color sequence."
   B.extend([{"key":f"B-{n}-{j}-train","split":"train","prompt":p,"response":answer,"content_words":n},
             {"key":f"B-{n}-{j}-heldout","split":"heldout","prompt":q,"response":answer,"content_words":n}])
 negatives=[{"key":"unsupported","prompt":"Today was quiet. What happened?","response":None},
            {"key":"ambiguous","prompt":"Red or blue may be present. No particular order is given. Which sequence?","response":None},
            {"key":"silence","prompt":"Please stay silent about the color red.","response":None}]
 return A,B,negatives
def freeze(core,rows):
 out=[]
 for r in rows:
  p=tuple(core.encode_text(r["prompt"]));require(p and EOS not in p,"source BPE missing")
  t=tuple(core.encode_text(r["response"]))if r["response"]is not None else()
  require(EOS not in t and (r["response"]is None or t and core.decode_tokens(list(t)).strip()==r["response"]),"unaltered exact answer BPE")
  if "word"in r:require(len(t)==1,"singleton acquired lexical BPE")
  if "content_words"in r:require(len(t)==r["content_words"],"fixed response-length BPE")
  out.append(dict(r,prompt_ids=p,response_ids=t))
 require(len({x["prompt_ids"]for x in out})==len(out),"duplicate BPE source")
 return out
def lexical_schedule(A,wave):
 # 24 presentations/wave, each 4-word cycle, rotated order and alternating two train templates.
 d={(x["word"],x["variant"]):x for x in A if x["split"]=="train"};out=[]
 for cycle in range(6):
  for j in range(4):
   w=WORDS[(j+wave+cycle)%4];v=(cycle+wave)%2
   out.append(d[w,v])
 require(len(out)==24 and all(sum(x["word"]==w and x["variant"]==v for x in out)==3 for w in WORDS for v in (0,1)),"balanced lexical exposure")
 return out
def sequence_schedule(B,wave):
 d={(x["content_words"],x["key"].split("-")[2]):x for x in B if x["split"]=="train"};out=[]
 # One presentation per source/length each wave; cycle length and initial word, fixed two waves.
 for j in range(4):
  for k in range(3):
   n=1+(k+j+wave)%3;out.append(d[n,str((j+wave)%4)])
 require(len(out)==12 and len({x["key"]for x in out})==12,"balanced varying response length")
 return out
def train(core,TokenizedDialogPair,rows,wave,scope,emit,guard):
 loop=core.spiking_language_loop;components=core._language_token_components;learn=loop.learn;state={"i":-1,"pending":None,"seen":0};expected=[list(x["response_ids"])+[EOS]for x in rows]
 def observed_components(*args,**kw):
  guard();pos=args[2]if len(args)>2 else kw["pos"];prefix=args[1]if len(args)>1 else kw["prefix"]
  require(type(pos)is int and pos>=0 and state["pending"]is None,"unconsumed native teacher position")
  if pos==0:state["i"]+=1;state["seen"]=0
  i=state["i"];require(0<=i<len(rows)and pos==state["seen"]and list(prefix)==expected[i][:pos]and pos<len(expected[i]),"actual native teacher schedule/prefix mismatch")
  result=components(*args,**kw);state["pending"]=(i,pos,result[1]);return result
 def observed_learn(out,target,*args,**kw):
  pending=state["pending"];require(pending is not None and pending[2]is out,"native writer source event mismatch")
  i,pos,_=pending;require(type(target)is int and target==expected[i][pos],"native teacher target mismatch")
  mod=kw["task_modulation"]if "task_modulation"in kw else args[1]if len(args)>1 else 1.
  lesson=f"wave{wave}-{i}-{rows[i]['key']}"
  with scope.teacher(out,target,pos,lesson,mod):
   r=learn(out,target,*args,**kw);scope.result(r)
  state["pending"]=None;state["seen"]+=1
  emit({"stage":"writer","wave":wave,"lesson_id":lesson,"receipt":scope.rows[-1]})
  return r
 before=int(core.chemistry.tick);old=core.life.cfg.language_full_window
 # Pair creation uses exact frozen BPE IDs, no live tokenization of novel prompt outside native schedule.
 pairs=[TokenizedDialogPair(f"next-native-position/{wave}/{i}/{x['key']}",list(x["prompt_ids"]),list(x["response_ids"]),1.,split="train")for i,x in enumerate(rows)]
 pair_ids=[core._training_pair_id(p)for p in pairs]
 try:
  core.life.cfg.language_full_window=True
  with scope,hook(core,"_language_token_components",observed_components),hook(loop,"learn",observed_learn):
   result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=("spiking","dendritic","hippocampus"),query_preparation_mode="native",mesh_recovery_extra_windows=0)
 finally:core.life.cfg.language_full_window=old
 require(state["pending"]is None and state["i"]==len(rows)-1 and len(scope.rows)==sum(map(len,expected))and core.chemistry.is_awake,"incomplete actual native teacher schedule")
 scored=sum(r["scored"]for r in scope.rows);require(scored==result["spiking_token_updates"],"native scored update mismatch")
 statuses=result["pair_training_statuses"];require(len(statuses)==len(rows),"actual pair credit inventory")
 offset=0
 for i,(p,status) in enumerate(zip(pair_ids,statuses)):
  actual=status["token_credit_receipts"];exp=expected[i];require(len(actual)==len(exp),"actual token credit count")
  for pos,r in enumerate(actual):
   wr=scope.rows[offset+pos];require(r["pair_id"]==p and r["target_position"]==pos and r["target_token_id"]==exp[pos] and r["prefix_ids"]==exp[:pos] and r["loss_status"]==wr["loss_status"],"native token credit identity")
  offset+=len(exp);emit({"stage":"native_pair_credit","wave":wave,"mode":scope.mode,"lesson_id":f"wave{wave}-{i}-{rows[i]['key']}","pair_id":p,"actual":actual})
 end=int(core.chemistry.tick)
 t={"stage":"training","wave":wave,"mode":scope.mode,"lessons":[x["key"]for x in rows],"physical_ticks":end-before,"start_tick":before,"end_tick":end,"expected_positions":sum(map(len,expected)),"scored":scored,"eventless":len(scope.rows)-scored,"native":{"sll":result["spiking_token_updates"],"dendritic":result["dendritic_tokens_trained"],"hippocampal":result["hippocampal_episodes_trained"]},"cloned_writer_sha":scope.patched_sha}
 emit(t);return t
def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,emit,guard):
 out={};origin=nr.digest(core)
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rows:
   guard();before=int(core.chemistry.tick);w=nr.data_sha256(core.spiking_language_loop.w_projector);want=list(x["response_ids"])+[EOS]if x["response"]is not None else[]
   ref=GenerationCase(x["key"],x["key"],x["prompt"],(x["response"]or "diagnostic-only",))
   with core.evaluation_context(external_backup_cache=cache):
    with observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(x["prompt"],max_tokens=5,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native")
    end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=5,recovery=1,release=True)
    require(len(ranks)==len(receipts),"actual rank/receipt mismatch")
    raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=5,expected_vocab_count=50257);raw.update(checked)
    exact=(raw["decision_ids"]==want and raw["learned_eos"] and raw["eventless_decisions"]==0 and raw["observed_output"].strip()==x["response"])if x["response"]is not None else None
    row={"stage":"panel","tag":tag,"case":x["key"],"expected":want if x["response"]is not None else None,"exact":exact,"actual":raw,"ranks":ranks,"receipts":receipts,"ticks":end-before}
   require(nr.digest(core)==origin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before,"actual free panel mutated owner")
   emit(row);out[x["key"]]=row
 return out
def run(a,emit):
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();require(available()>=5033165,"resource start")
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,"bounded fresh owner resource")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  require(core.eos_token_id==EOS and set(core._id_to_token_raw)==set(ids),"actual public full BPE")
  A,B,U=design();allrows=freeze(core,A+B+U);A=allrows[:len(A)];B=allrows[len(A):len(A)+len(B)];U=allrows[-len(U):]
  # All source/answer BPE IDs are frozen before pristine owner pin; no live prep after acquisition outside native calls.
  initial=nr.digest(core);emit({"stage":"start","source":{"reference":MAIN,"runtime":RUNTIME,"observer":OBSERVER_SHA},"seed":SEED,"owner":initial,"cases":allrows,"arms":ARMS,"role":"actual BPE lexical then varied-length sequence; not autonomous parser"})
  lex=[x for x in A if x["variant"]in(0,2)];fresh=panel(core,lex,ids,nr,observe,GenerationCase,score_raw,"fresh-A",emit,guard)
  caps=[]
  for w in range(1,4):
   guard();scope=PositionScope(core.spiking_language_loop,"stock_observe");train(core,Pair,lexical_schedule(A,w),w,scope,emit,guard);caps+=scope.rows
  acquired=panel(core,lex,ids,nr,observe,GenerationCase,score_raw,"acquired-A",emit,guard)
  hold=[x["key"]for x in lex if x["split"]=="heldout"]
  if not(all(x["exact"]for x in acquired.values())and all(fresh[k]["exact"]is False and fresh[k]["ranks"] and fresh[k]["ranks"][0]["eventful"]for k in hold)):
   emit({"stage":"terminal","status":"NOT_ACCEPTED","reason":"strict A8 genuine newly acquired heldout gate","A_exact":sum(x["exact"]for x in acquired.values()),"heldout_n":len(hold),"B_started":False});return
  try:cap=cap_from_acquisition(caps)
  except ValueError as e:
   emit({"stage":"terminal","status":"NOT_ACCEPTED","reason":"train-only norm cap unavailable","error":str(e),"B_started":False});return
  b0=panel(core,B+U,ids,nr,observe,GenerationCase,score_raw,"preB",emit,guard);pre=nr.digest(core)
  snapshot=core.export_runtime_state();pin=nr.data_sha256(snapshot);rng=torch.get_rng_state().clone();py_rng=random.getstate();np_rng=np.random.get_state()
  results={};ledgers={};doses={}
  def restore():
   core.load_runtime_state(snapshot,remove_missing_attributes=True);torch.set_rng_state(rng);random.setstate(py_rng);np.random.set_state(np_rng)
   require(nr.digest(core)==pre and nr.data_sha256(snapshot)==pin,"exact acquired owner restore")
  for mode in ARMS:
   guard();restore();allwriter=[];doses[mode]=[]
   try:
    for wave in(4,5):
     guard();scope=PositionScope(core.spiking_language_loop,mode,cap if mode in("onset_matched","eos_matched")else None)
     t=train(core,Pair,sequence_schedule(B,wave),wave,scope,emit,guard);allwriter+=scope.rows;doses[mode].append(t["physical_ticks"])
    results[mode]=panel(core,lex+B+U,ids,nr,observe,GenerationCase,score_raw,mode+"-post",emit,guard);ledgers[mode]=allwriter
   finally:restore()
  lessons=[f"wave{w}-{i}-{x['key']}"for w in(4,5)for i,x in enumerate(sequence_schedule(B,w))]
  match=matched_onset_eos(ledgers["onset_matched"],ledgers["eos_matched"],lessons,cap)
  match["physical_dose_equal"]=doses["onset_matched"]==doses["eos_matched"]
  match["norm_matched_policy_comparison_eligible"]=match["matched"]and match["physical_dose_equal"]and all(r["scored"]for mode in ("onset_matched","eos_matched")for r in ledgers[mode]);match["direct_mechanism_claim"]=False
  outcomes={}
  for mode,rr in results.items():
   outcomes[mode]={"old_A_exact":sum(rr[x["key"]]["exact"]for x in lex),"B_train_exact":sum(rr[x["key"]]["exact"]for x in B if x["split"]=="train"),"B_heldout_exact":sum(rr[x["key"]]["exact"]for x in B if x["split"]=="heldout"),"B_newly_correct_eventful_heldout":sum(rr[x["key"]]["exact"]and b0[x["key"]]["exact"]is False and b0[x["key"]]["ranks"][0]["eventful"]for x in B if x["split"]=="heldout"),"retained_old_A8":all(rr[x["key"]]["exact"]for x in lex),"negative_immediate_eos":sum(rr[x["key"]]["actual"]["immediate_eos"]for x in U),"dose":doses[mode]}
  emit({"stage":"terminal","status":"COMPLETE","strict_A8":True,"cap":cap,"direct_budget_match":match,"outcomes":outcomes,"same_acquired_owner_restore":nr.digest(core)==pre,"seconds":time.monotonic()-start,"rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"release_permitted":False})
 finally:core.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);ap.add_argument("--assets",type=Path,required=True);ap.add_argument("--out",type=Path);ap.add_argument("--verify-only",action="store_true");a=ap.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
 if a.verify_only:
  require(a.out is None,"verify-only no output");source(a.repo,a.assets);print("SOURCE_AND_ASSETS_PASS");return
 require(a.out is not None and not a.out.exists(),"unique output")
 written=0
 with a.out.open("x",encoding="utf-8")as f:
  def emit(r):
   nonlocal written
   line=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";written+=len(line.encode());require(written<=512*1024**2,"evidence storage cap");f.write(line);f.flush()
  try:run(a,emit)
  except BaseException as e:
   emit({"stage":"terminal","status":"FAIL","error_type":type(e).__name__,"error":str(e),"release_permitted":False});raise
if __name__=="__main__":main()
