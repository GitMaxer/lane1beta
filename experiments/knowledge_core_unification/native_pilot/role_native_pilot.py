#!/usr/bin/env python3
"""Actual native multidimensional role-witness research pilot, one fresh process per arm.
No default activation, checkpoint, oracle token steering, or external W fit.
"""
import argparse,contextlib,hashlib,json,random,resource,sys,time
from pathlib import Path
import numpy as np
import acquired_position_runner as ar
import fresh_source_alias_capture as cap
import fallback_source_preservation as fb
import fallback_native_acquisition_2917 as a2917
import role_source_panel as rp
import scoped_writer as sw
import scoped_query as sq
PINS={ar:"41c153964f1025b85fb661b6aa7a5269b21b9b73dca6ce9f7592c9e451d09ca8",cap:"c3c58daa8072b09de0bd7da19b6af00e2e888caf2a8c876b1e8cafc8ac4f5457",fb:"28786270f1a958ac4d1521eeddd736e5717bf6d39921fa55bc0de353d567c7e9",a2917:"11904658a9b5e9f6a2d7a4be58715ea1b33e4cba5a23658514146f09d408d577",rp:"500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd",sw:"9a87c74ac8445f554800cb38b07c69cd31f9ceace853d3f728ad7fb3fc5edc5b",sq:"4d07835900e17554fea3dc58bbdc3d4688142e97c89ba7867ba798301289a8fe"}
MODES=sq.MODES
PREFLIGHT_SEED=2931
PREFLIGHT_TRAIN=("train-0-0-giver-0","train-0-0-receiver-0","train-0-1-giver-0","train-0-1-receiver-0")
PREFLIGHT_PANEL=("train-0-0-giver-0","train-0-0-receiver-0","heldout-0-0-giver-2","heldout-0-0-receiver-2","unknown-person","ambiguous-giver","conflicting-giver")
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def freeze(core,events):
 # Source declaration exists independently of supervised truth. No teacher ID
 # is passed to the source occurrence registry, role vector, writer admission,
 # cleanup, or scoped explicit-row apical resolver.
 sources=rp.declaration(events);truth=rp.teacher_inventory();rows=[]
 for e in events:
  response=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));req(p and ar.EOS not in p,"actual public input BPE")
  if response is not None:
   out=tuple(core.encode_text(response));req(out==(rp.NAME_IDS[rp.NAMES.index(response)],),"fixed actual full BPE identity token")
  else:out=()
  rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=response,response_ids=out,split=e.split,word=response,source_role=e.requested_role,template=e.template))
 req(len({r["prompt_ids"]for r in rows})==len(rows),"duplicate actual BPE source")
 return sources,rows
@contextlib.contextmanager
def mode_scope(core,Flat,mode,query,sham,training=False):
 with a2917.mode_scope(core,Flat,"stock"if mode=="stock"else"primary3",sham)as clone_sha:
  if query is None:yield clone_sha
  else:
   with query.scope(training=training):yield clone_sha
def panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,query,emit,guard,max_tokens=4):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector)
 side=None if query is None else query.writer._digest_rows()
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rows:
   guard();before=int(core.chemistry.tick);want=list(x["response_ids"])+[ar.EOS]if x["response"]is not None else[];ref=GenerationCase(x["key"],x["key"],x["prompt"],(x["response"]or "diagnostic-only",));sham=[]
   query_events=[]
   if query is not None:query.emit=query_events.append
   try:
    with core.evaluation_context(external_backup_cache=cache):
     with mode_scope(core,Flat,mode,query,sham)as clone_sha,cap.observe_source(core,"stock")as events,observe(core,want,ids,1)as(ranks,receipts):
      gen=core.pure_neural_generate_response(x["prompt"],max_tokens=max_tokens,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native",enable_multi_hop=False)
     end=int(core.chemistry.tick);checked=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=max_tokens,recovery=1,release=True)
     raw=score_raw(ref,gen,eos_token_id=ar.EOS,physical_ticks=end-before,max_tokens=max_tokens,expected_vocab_count=50257);raw.update(checked)
   finally:
    if query is not None:query.emit=emit
   req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before,"same actual native owner/W/clock restored")
   if query is not None:req(query.writer._digest_rows()==side and query.lease is None,"evaluation touched scoped memory")
   exact=(raw["decision_ids"]==want and raw["learned_eos"]and raw["eventless_decisions"]==0 and raw["observed_output"].strip()==x["response"])if want else None
   phys=[e for e in events if e["stage"]=="physical"];req([e["tick"]for e in phys]==list(range(before+1,end+1)),"actual physical capture incomplete")
   e=dict(stage="panel",tag=tag,mode=mode,key=x["key"],split=x["split"],role=x["source_role"],expected=want if want else None,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,scoped=query_events,clone_sha=clone_sha,owner_after=pin,sidecar_after=side)
   emit(e);out[x["key"]]=e
 return out
def anchor(core,cases,source_decl,baseline,nr,seed):
 body=dict(seed=seed,source=ar.RUNTIME,owner=nr.digest(core),cases=cases,source_declaration=source_decl,stock_initial=[
   dict(key=k,decision_ids=r["actual"]["decision_ids"],ticks=r["actual"]["physical_ticks"],ranks=[{x:q[x]for x in ("position","prefix","eventful","feature_sha256","score_f32_sha256")}for q in r["ranks"]],receipts=r["receipts"],events=r["events"])for k,r in sorted(baseline.items())])
 return sha(json.dumps(body,sort_keys=True,separators=(",",":"),allow_nan=False).encode()),body
def train_wave(core,Flat,rows,Pair,wave,mode,writer,query,emit,nr,guard):
 # Prior actual training observer retains raw native teacher/source/CA3 writes;
 # scoped writer logs independent eligible-only decision/actual trace.
 scope=ar.PositionScope(core.spiking_language_loop,"stock_observe")
 orig_mode="stock"if mode=="stock"else"primary3"
 def observed(r):emit(dict(r,pilot_mode=mode))
 with contextlib.ExitStack()as stack:
  if writer is not None:
   stack.enter_context(writer.batch_scope(core,[x["key"]for x in rows],observed))
   stack.enter_context(query.scope(training=True))
  stack.enter_context(a2917.observe_training(core,Flat,orig_mode,rows,wave,observed,nr,guard))
  result=ar.train(core,Pair,rows,wave,scope,observed,guard)
 req(result["physical_ticks"]==10*len(rows),"fixed actual physical training budget")
 return result
def run(a,emit):
 req(all(sha(Path(mod.__file__).read_bytes())==pin for mod,pin in PINS.items()),"unreviewed exact source helpers")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=ar.source(a.repo,a.assets)
 seed=PREFLIGHT_SEED if a.preflight else rp.SEED
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic();req(ar.available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<(600 if a.preflight else 2400)and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and ar.available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=rp.panel();decl,rows=freeze(core,events);mapping={r["key"]:r for r in rows};pin=nr.digest(core)
  emit(dict(stage="start",seed=seed,preflight=a.preflight,mode=a.mode,owner=pin,source=ar.RUNTIME,source_declaration=decl,cases=rows,no_autonomous_parser_claim=True))
  if a.mode in MODES[2:]:writer=sw.ScopedWriter(core,events,opposite=(a.mode=="opposite"));query=sq.QueryController(core,writer,a.mode,emit)
  else:query=None
  if a.preflight:
   req(a.mode=="witness_geometry","fixed mechanical preflight arm")
   off_rows=[mapping[k]for k in PREFLIGHT_TRAIN[:2]]
   off0=panel(core,Flat,off_rows,ids,nr,observe,GenerationCase,score_raw,"off-reference","stock",None,emit,guard,max_tokens=1)
   off1=panel(core,Flat,off_rows,ids,nr,observe,GenerationCase,score_raw,"off-repeat","stock",None,emit,guard,max_tokens=1)
   req(all(all(off0[k][f]==off1[k][f]for f in ("actual","ranks","receipts","events","owner_after"))for k in off0),"disabled/stock exact repeat failed")
   req(nr.digest(core)==pin and len(writer.rows)==0,"disabled sidecar mutated native owner")
   emit(dict(stage="off_parity",status="PASS",cases=2))
   train_wave(core,Flat,[mapping[k]for k in PREFLIGHT_TRAIN],Pair,1,a.mode,writer,query,emit,nr,guard)
   req(len(writer.rows)>=4 and len({r.receipt.key for r in writer.rows})==4,"actual distinct witnessed role rows")
   post=panel(core,Flat,[mapping[k]for k in PREFLIGHT_PANEL],ids,nr,observe,GenerationCase,score_raw,"mechanical-post",a.mode,query,emit,guard,max_tokens=2)
   scoped_positive=sum(any(e["stage"]=="scoped_selected_row"and e["authority"]for e in r["scoped"])for r in post.values()if r["split"]!="negative")
   for k in ("unknown-person","ambiguous-giver","conflicting-giver"):
    req(not any(e["stage"]=="scoped_cleanup"and e["authority"]for e in post[k]["scoped"]),"unsupported source acquired false authority")
   apical_positive=sum(any(e["stage"]=="scoped_apical"and e["row"]is not None and e["trace_status"]=="unique"for e in r["scoped"])for r in post.values()if r["split"]!="negative")
   req(scoped_positive>=2 and apical_positive>=1,"actual witnessed selected+native apical reader mechanical gate")
   revoked_key=PREFLIGHT_TRAIN[0];event=writer.events[revoked_key];rec=writer.receipts[(revoked_key,event.selected())];writer.registry.revoke(rec.occurrence_id)
   revoked=panel(core,Flat,[mapping[revoked_key],mapping["heldout-0-0-giver-2"]],ids,nr,observe,GenerationCase,score_raw,"revoked",a.mode,query,emit,guard,max_tokens=1)
   req(all(not any(e["stage"]=="scoped_cleanup"and e["authority"]for e in r["scoped"])and not any(e["stage"]=="scoped_apical"and e["row"]is not None for e in r["scoped"])for r in revoked.values()),"revoked witnessed row retrieved")
   emit(dict(stage="revocation",status="PASS",source=revoked_key,occurrence=rec.occurrence_id,registry_epoch=writer.registry.epoch,cases=2,sidecar_rows_retained=len(writer.rows)))
   emit(dict(stage="terminal",status="MECHANICAL_COMPLETE",rows=len(writer.rows),scoped_positive=scoped_positive,apical_positive=apical_positive,semantic_claim=False,acquisition_claim=False,release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start));return
  lex=[x for x in rows if x["split"]=="heldout"or x["split"]=="train"and x["template"]==0]
  req(len(lex)==16,"fixed train/heldout role evaluation panel")
  baseline=panel(core,Flat,lex,ids,nr,observe,GenerationCase,score_raw,"stock-initial","stock",None,emit,guard)
  ah,body=anchor(core,rows,decl,baseline,nr,seed);emit(dict(stage="initial_anchor",sha256=ah,body=body))
  if a.mode!="stock":req(ah==a.stock_anchor_sha,"actual stock initial-only anchor mismatch")
  pre=baseline if a.mode=="stock"else panel(core,Flat,lex,ids,nr,observe,GenerationCase,score_raw,"mode-initial",a.mode,query,emit,guard)
  held=[x["key"]for x in lex if x["split"]=="heldout"]
  if not all(pre[k]["exact"]is False and pre[k]["ranks"]and pre[k]["ranks"][0]["eventful"]for k in held):
   emit(dict(stage="terminal",status="NOT_ACCEPTED",reason="heldout not initially genuine eventful wrong",training_started=False,release_permitted=False));return
  req(nr.digest(core)==pin,"before-training pristine owner exact")
  for wave in range(1,4):
   guard();scheduled=[mapping[e.source_id]for e in rp.schedule(events,wave)]
   train_wave(core,Flat,scheduled,Pair,wave,a.mode,writer,query,emit,nr,guard)
  learned=panel(core,Flat,lex,ids,nr,observe,GenerationCase,score_raw,"post-A",a.mode,query,emit,guard)
  negative=panel(core,Flat,[x for x in rows if x["split"]=="negative"],ids,nr,observe,GenerationCase,score_raw,"negative",a.mode,query,emit,guard)
  if query is not None:
   req(all(not any(e["stage"]=="scoped_cleanup"and e["authority"]for e in r["scoped"])for r in negative.values()),"unsupported source got false scoped authority")
  per_role={k:sum(r["exact"]for r in learned.values()if r["role"]==k)for k in rp.ROLES}
  emit(dict(stage="terminal",status="COMPLETE",strict_A16=all(r["exact"]for r in learned.values()),train_exact=sum(r["exact"]for r in learned.values()if r["split"]=="train"),heldout_exact=sum(learned[k]["exact"]for k in held),per_role=per_role,source_rows=len(writer.rows)if writer is not None else None,final_owner=nr.digest(core),B_started=False,release_permitted=False,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--stock-anchor-sha");p.add_argument("--out",type=Path,required=True);p.add_argument("--preflight",action="store_true");a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 req((a.preflight and a.mode=="witness_geometry"and a.stock_anchor_sha is None)or (not a.preflight and ((a.mode=="stock"and a.stock_anchor_sha is None)or(a.mode!="stock"and isinstance(a.stock_anchor_sha,str)and len(a.stock_anchor_sha)==64))),"fixed preflight or actual initial-only stock anchor required")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(l);req(written<=350*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except sw.AdmissionAbstention as e:emit(dict(stage="terminal",status="NOT_ACCEPTED",reason=str(e),discarded_disposable_owner=True,release_permitted=False))
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
