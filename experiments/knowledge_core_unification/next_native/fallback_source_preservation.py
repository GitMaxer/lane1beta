#!/usr/bin/env python3
"""Read-only fallback source-preservation qualification, exact current source; no labels or training."""
import __future__,argparse,ast,contextlib,copy,hashlib,inspect,json,random,resource,sys,textwrap,time,types
from pathlib import Path
import numpy as np
import acquired_position_runner as ar
import fresh_source_alias_capture as cap
PRIOR_SHA="c4cc641f1928f486806990c5c94175d00064c5987d996b8eca356fd8c90687c8"
CAP_SHA="c3c58daa8072b09de0bd7da19b6af00e2e888caf2a8c876b1e8cafc8ac4f5457"
FLAT_SHA="cdb85a739ec642338e11862a1546c1bff48a18b8f2da16bc9f88284d0e646709"
MODES=("stock","primary3","exact_all","sham")
NEW=(
 ("short-cat","A cat waits by the gate. Report the animal."),
 ("short-dog","A dog waits by the gate. Report the animal."),
 ("long-rabbit","Rabbit waits near the gate. Report animal."),
 ("long-lizard","Lizard waits near the gate. Report animal."),
 ("neg-positive","Mira is calm. Report the state."),
 ("neg-negative","Mira is not calm. Report the state."),
 ("punct-question","A cat waits. Is it here?"),
 ("punct-exclamation","A cat waits. Is it here!"),
 ("unicode-accent","A café opens. Describe the place."),
 ("unicode-plain","A cafe opens. Describe the place."),
 ("utf8-cat","Mark sees 🐈. Report the symbol."),
 ("utf8-dog","Mark sees 🐕. Report the symbol."),
 ("unsupported-tiny","a!"),
 ("unsupported-punct","?"),
)
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def selection(core,ids):
 strip=" .,!?;:'()[]{}"+chr(34)
 pieces=[core.decode_token(t).strip(strip)for t in ids]
 high=[i for i,p in enumerate(pieces)if len(p)>=4 and p.lower()not in core.CONTENT_STOP]
 medium=[i for i,p in enumerate(pieces)if len(p)>=3 and p.lower()not in core.CONTENT_STOP]
 stock=high or list(range(len(ids)));primary=medium or list(range(len(ids)))
 req([ids[i]for i in primary]==(core.clause_content_ids(ids)or ids),"exact primary convention")
 return pieces,stock,primary
def sham_ids(core,ids,log):
 pieces,stock,primary=selection(core,ids)
 # This is deliberately a source-only counterfactual, NOT a valid proposed fallback:
 # replace only new 3-char candidate positions with already observed <=3-char IDs.
 # Retained high-length IDs, their positions, length and per-slot ACh weights stay exact.
 added=[i for i in primary if i not in stock]
 pool=[i for i,p in enumerate(pieces)if i not in primary and len(p)<=3]
 if not set(stock)<=set(primary)or any(len(pieces[i])!=3 for i in added)or (added and not pool):
  log(dict(eligible=False,reason="no additive source-only slot-matched sham",input_ids=list(ids),stock=[ids[i]for i in stock],primary=[ids[i]for i in primary],chosen=[ids[i]for i in stock]));return [ids[i]for i in stock]
 repl={i:pool[j%len(pool)]for j,i in enumerate(added)}
 chosen=[ids[repl.get(i,i)]for i in primary];req(len(chosen)==len(primary),"sham cardinality")
 log(dict(eligible=True,input_ids=list(ids),stock=[ids[i]for i in stock],primary=[ids[i]for i in primary],chosen=chosen,replacements=[dict(site=i,source_site=j)for i,j in repl.items()],matched="actual token count, retained high-length positions, per-slot ACh weight; not output geometry"))
 return chosen
def compiled(flat_cls,mode,log):
 original=flat_cls.compute_clause_attractor_poles
 lines,first=inspect.getsourcelines(original);src=textwrap.dedent("".join(lines));req(sha(src.encode())==FLAT_SHA and first==5424,"unreviewed fallback source")
 tree=ast.parse(src);matches=[a for a in ast.walk(tree)if isinstance(a,ast.Assign)and len(a.targets)==1 and isinstance(a.targets[0],ast.Name)and a.targets[0].id=="c_ids"]
 req(len(matches)==1,"fallback seam cardinality");target=matches[0]
 expr={"primary3":"self.clause_content_ids(u_ids) or u_ids","exact_all":"u_ids","sham":"_source_only_sham(self,u_ids)"}[mode]
 prior=copy.deepcopy(tree);original_value=copy.deepcopy(target.value)
 target.value=ast.copy_location(ast.parse(expr,mode="eval").body,target.value);ast.fix_missing_locations(tree)
 # Prove literal AST equality after restoring the sole changed fallback expression.
 proof=copy.deepcopy(tree);mt=[a for a in ast.walk(proof)if isinstance(a,ast.Assign)and len(a.targets)==1 and isinstance(a.targets[0],ast.Name)and a.targets[0].id=="c_ids"]
 mt[0].value=original_value;req(ast.dump(prior)==ast.dump(proof),"non-fallback AST change")
 digest=sha(ast.dump(tree).encode());ast.increment_lineno(tree,first-1)
 ns=dict(original.__globals__,_source_only_sham=lambda self,ids:sham_ids(self,ids,log));exec(compile(tree,inspect.getsourcefile(original),"exec",flags=__future__.annotations.compiler_flag,dont_inherit=True),ns)
 return ns[original.__name__],digest
def run(a,emit):
 req(sha(Path(cap.__file__).read_bytes())==CAP_SHA and sha(Path(ar.__file__).read_bytes())==cap.SOURCE_SHA,"capture/runner changed")
 req(sha(a.prior.read_bytes())==PRIOR_SHA,"prior raw changed");prior=list(map(json.loads,a.prior.open()));before={x["case"]:x for x in prior if x["stage"]=="panel"and x["tag"]=="fresh-A"}
 req(prior[0]["owner"]==cap.OWNER,"prior owner")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(ar.SEED);np.random.seed(ar.SEED);torch.manual_seed(ar.SEED)
 start=time.monotonic();req(ar.available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<1200 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and ar.available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=ar.SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  A,B,U=ar.design();allrows=ar.freeze(core,A+B+U);case={x["key"]:x for x in allrows};cases=[(k,case[k]["prompt"])for k in cap.KEYS]+list(NEW)
  req(len(cases)==20 and len(set(k for k,_ in cases))==20 and len(set(q for _,q in cases))==20,"fixed panel")
  pin=nr.digest(core);req(pin==cap.OWNER,"fresh owner not exact prior pre-A");w=nr.data_sha256(core.spiking_language_loop.w_projector)
  emit(dict(stage="start",owner=pin,prior=PRIOR_SHA,source=ar.RUNTIME,cases=cases,modes=MODES,primary_path="AST unchanged"))
  stock={};parity=[]
  for mode in MODES:
   for key,prompt in cases:
    guard();before_tick=int(core.chemistry.tick);sham_log=[];ref=GenerationCase(key,key,prompt,("diagnostic-only",))
    with core.evaluation_context():
     # New BPE prep is INSIDE the exact native scope, not persistent cache mutation.
     prompt_ids=list(core.encode_text(prompt));req(prompt_ids and ar.EOS not in prompt_ids,"actual source IDs")
     if key in case:req(tuple(prompt_ids)==case[key]["prompt_ids"],"prior frozen BPE")
     with contextlib.ExitStack()as stack:
      if mode!="stock":
       method,clone_sha=compiled(Flat,mode,sham_log.append);stack.enter_context(ar.hook(core,"compute_clause_attractor_poles",types.MethodType(method,core)))
      else:clone_sha=None
      events=stack.enter_context(cap.observe_source(core,"stock"));ranks,receipts=stack.enter_context(observe(core,[],ids,1))
      gen=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native")
     end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before_tick,end_tick=end,max_tokens=1,recovery=1,release=True)
     raw=score_raw(ref,gen,eos_token_id=ar.EOS,physical_ticks=end-before_tick,max_tokens=1,expected_vocab_count=50257);raw.update(checked)
    req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before_tick,"fresh owner exact return")
    phys=[e for e in events if e["stage"]=="physical"];req([e["tick"]for e in phys]==list(range(before_tick+1,end+1)),"actual physical capture incomplete")
    req(len(ranks)==len(receipts)==1,"actual one native decision")
    fallback=[e for e in events if e["stage"]=="stimulus_vector"and e["caller"]==["compute_clause_attractor_poles",5582]]
    req(len(fallback)<=1,"fallback call count")
    e=dict(stage="case",mode=mode,key=key,prompt=prompt,prompt_ids=prompt_ids,actual=raw,ranks=ranks,receipts=receipts,events=events,fallback_ids=fallback[0]["ids"]if fallback else None,sham=sham_log,clone_sha=clone_sha,owner_after=pin)
    if mode=="stock":
     if key in before:req(ranks[0]["score_f32_sha256"]==before[key]["ranks"][0]["score_f32_sha256"]and ranks[0]["feature_sha256"]==before[key]["ranks"][0]["feature_sha256"],"stock historical first-score parity")
     stock[key]=dict(fallback=e["fallback_ids"],score=ranks[0]["score_f32_sha256"],read=ranks[0]["feature_sha256"],events=events,decision=raw["decision_ids"])
    else:
     z=stock[key];no_change=e["fallback_ids"]==z["fallback"]
     if no_change:
      req(ranks[0]["score_f32_sha256"]==z["score"]and ranks[0]["feature_sha256"]==z["read"]and raw["decision_ids"]==z["decision"]and [v for v in events if v["stage"]!="primary_filter"]==[v for v in z["events"]if v["stage"]!="primary_filter"],"unchanged fallback altered actual source/physical/read")
     parity.append(dict(mode=mode,key=key,fallback_unchanged=no_change,exact_nochange=no_change))
    emit(e)
  emit(dict(stage="terminal",status="COMPLETE",owner=pin,semantic_claim=False,cases=len(cases)*len(MODES),parity=parity,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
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
