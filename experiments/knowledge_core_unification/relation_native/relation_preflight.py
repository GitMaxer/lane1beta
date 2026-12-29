#!/usr/bin/env python3
"""Prospective seed2959 four-lesson actual native relation mechanical gate.
No A72, no autonomous parser, no external W, no B or default activation.
"""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import panel as rp
import relational_fact_proposal as lp
import relation_writer as rw
import relation_query as rq
import relation_token as rt
import trace_bank as tb
import edge_index as ei
from acquired_position_runner import available
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256
PINS={orig:"478453ac1209492079ffe2844840d9273074d8bc7c5e99499c5b63ac9ea0e42d",rp:"8641267dd15b7b846b5bd8e813f33a40bfcc3d39c49272d5281f36d8578c0988",lp:"93b2a5d20a6b7cdb1ab20f32d176bec59403c6286def39618bb8555b52017848",rw:"ae9b78fb1a5502677e33d9fb5ee596151c86a7e804db0fdc8ea103d0a1cca974",rq:"5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a",rt:"3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5",tb:"d53b5273e0f1f04387ae38b7ed6d999576f60d23055aab6f577f96c0bc426211",ei:"3fc38ef4e0339efee13ca0cb77f7aa1da76130b07bdf2f863699c50fcce3b76b"}
SEED=2959
TRAIN=("train-0-0-giver-0","train-1-0-giver-0","train-0-1-giver-0","train-1-1-giver-0")
HELD=("held-0-0-giver","held-1-0-giver","held-0-1-giver","held-1-1-giver")
NEGATIVE=("neg-unknown-person","neg-unknown-context","neg-ambiguous-context","neg-conflicting-relation","neg-negated","neg-missing-relation")
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def freeze(core,events,facts):
 # Teacher fixture belongs to the actual supervised driver ONLY. Source
 # writer, context proposal, row/trace source gate never see this inventory.
 truth=rp.teacher_inventory(events,facts);rows=[]
 for e in events:
  t=truth[e.source_id];response=t.get("response")if t["status"]=="known"else None
  p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(response))if response is not None else()
  req(p and orig.ar.EOS not in p and (response is None or len(out)==1 and response.encode()not in e.raw and out[0]not in p),"actual answer absent from original prompt/BPE")
  rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=response,response_ids=out,split=e.split,word=response,source_role=e.cue.role,template=e.wrapper))
 req(len({r['prompt_ids']for r in rows})==54,"distinct actual full BPE source")
 return rows
def run(a,emit):
 req(all(sha(Path(m.__file__).read_bytes())==h for m,h in(PINS|orig.PINS|rq.PINS|rw.PINS).items()),"exact relation native helper source")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<1200 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=rp.source_panel();facts=rp.observed_facts();rows=freeze(core,events,facts);mapping={r['key']:r for r in rows};pin=nr.digest(core)
  req(core.chemistry.tick==0,"fresh native clock")
  emit(dict(stage="start",seed=SEED,source=orig.ar.RUNTIME,owner=pin,cases=rows,source_declaration=[e.declare()for e in events],training=TRAIN,held=HELD,negative=NEGATIVE,acquisition_claim=False))
  writer=rw.RelationWriter(core,events,facts)
  controllers={m:rq.RelationQuery(core,writer,m,emit)for m in rt.MODES}
  def panel(keys,tag,mode="context",max_tokens=1):
   ctrl=None if mode=="stock"else controllers[mode]
   return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,ctrl,emit,guard,max_tokens=max_tokens)
  stock=panel(TRAIN[:2],"off-reference","stock");repeat=panel(TRAIN[:2],"off-repeat","stock")
  req(all(all(stock[k][f]==repeat[k][f]for f in("actual","ranks","receipts","events","owner_after"))for k in stock),"disabled pristine parity")
  ah,body=orig.anchor(core,rows,[e.declare()for e in events],stock,nr,SEED);emit(dict(stage="initial_anchor",sha256=ah,body=body))
  req(nr.digest(core)==pin and len(writer.rows)==0 and writer.fact_bank.counts()["events"]==0 and core.chemistry.tick==0,"actual pristine owner")
  result=orig.train_wave(core,Flat,[mapping[k]for k in TRAIN],Pair,1,"context",writer,controllers["context"],emit,nr,guard)
  req(result["physical_ticks"]==40 and core.chemistry.tick==40,"fixed real native training clock")
  req(len(writer.rows)==2 and len({r.receipt.key for r in writer.rows})==2,"two actual stable cue-role rows")
  global_status=[writer.ro.episode_trace_status(i)for i in range(len(writer.rows))]
  req(global_status==["ambiguous","ambiguous"],"actual original global conflicting trace semantics")
  counts=writer.fact_bank.counts();req(counts["events"]==counts["facts"]==4 and not counts["quarantined"],"four actual native context trace captures")
  post=dict(owner=nr.digest(core),W=data_sha256(core.spiking_language_loop.w_projector),clock=int(core.chemistry.tick),bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),fact_counts=counts,index_counts=writer.index.counts(),native_trace=data_sha256([writer.ro.w_episode_trace,writer.ro.w_episode_trace_len]))
  emit(dict(stage="post_anchor",**post,global_trace_status=global_status))
  def rewind(tag,mode):
   req(nr.digest(core)==post["owner"]and data_sha256(core.spiking_language_loop.w_projector)==post["W"]and core.chemistry.tick==post["clock"]and capture_bank(writer.ro).digest()==post["bank"]and writer._digest_rows()==post["sidecar"]and writer.fact_bank.counts()==post["fact_counts"]and writer.index.counts()==post["index_counts"]and data_sha256([writer.ro.w_episode_trace,writer.ro.w_episode_trace_len])==post["native_trace"],"complete actual native owner/sidecar rewind")
   emit(dict(stage="rewind",tag=tag,mode=mode,**post,source_epoch=writer.registry.epoch,fact_source_epoch=writer.fact_registry.sources.epoch))
  def selected(r):
   return [x for x in r["scoped"]if x["stage"]=="relation_selected"and x["authority"]]
  def trace(r):
   return [x for x in r["scoped"]if x["stage"]=="relation_apical"and x["trace_status"]=="unique"]
  def mix(r):
   return [x for x in r["scoped"]if x["stage"]=="relation_token_transport"]
  known={}
  for mode in rt.MODES:
   k=panel(TRAIN+HELD,"known/"+mode,mode);known[mode]=k;rewind("known",mode)
   req(all(len(selected(r))==1 and len(mix(r))==1 and mix(r)[0]["source_proposal"] for r in k.values()),"actual known source row/token context")
   req(all(mix(r)[0]["applied"]==(mode!="off")for r in k.values()),"actual matched context/sham support")
   if mode=="fact":req(all(len(trace(r))==1 and trace(r)[0]["row"]==selected(r)[0]["row"]and trace(r)[0]["onset_target_injected"]is False for r in k.values()),"actual acquired fact trace read")
   else:req(all(not trace(r)for r in k.values()),"trace-withheld actual control")
  # Actual stable selected source and context distinction for each context pair.
  pair_results=[]
  for akey,bkey in((TRAIN[0],TRAIN[1]),(TRAIN[2],TRAIN[3]),(HELD[0],HELD[1]),(HELD[2],HELD[3])):
   report={}
   for mode,group in known.items():
    a0,b0=group[akey],group[bkey]
    req(selected(a0)[0]["row"]==selected(b0)[0]["row"],"stable identity row changes with context")
    x,y=mix(a0)[0],mix(b0)[0]
    req(x["context_sha"]!=y["context_sha"],"independent observed contexts not distinct")
    f0=a0["ranks"][0]["feature_sha256"]if a0["ranks"]and a0["ranks"][0]["eventful"]else None
    f1=b0["ranks"][0]["feature_sha256"]if b0["ranks"]and b0["ranks"][0]["eventful"]else None
    report[mode]=dict(same_row=selected(a0)[0]["row"],input_distinct=x["actual_transmitted_sha"]!=y["actual_transmitted_sha"],read_distinct=(f0!=f1)if f0 is not None and f1 is not None else None,score_distinct=(a0["ranks"][0]["score_f32_sha256"]!=b0["ranks"][0]["score_f32_sha256"])if f0 is not None and f1 is not None else None)
   pair_results.append(dict(pair=[akey,bkey],modes=report));emit(dict(stage="context_pair",pair=[akey,bkey],modes=report))
  for mode in("context","fact"):
   bad=panel(NEGATIVE,"negative/"+mode,mode);rewind("negative",mode)
   req(all(not trace(r)for r in bad.values()),"negative relation got native trace authority")
   for k,r in bad.items():
    if k not in("neg-conflicting-relation","neg-missing-relation"):
     req(not selected(r)and all(not x["source_proposal"]and not x["applied"]for x in mix(r)),"invalid input source got native context/row")
  # Explicit current-query cue and context revocations, source-only geometry
  # and row authority both fail on those exact source occurrences.
  for sid,part in((HELD[0],1),(HELD[1],0)):
   rec=writer.receipts[sid][part];writer.registry.revoke(rec.occurrence_id)
   emit(dict(stage="revoke_query",source=sid,occurrence=rec.occurrence_id,role=rec.role))
   for mode in("context","fact"):
    p=panel((sid,),"revoked-query/"+mode,mode)[sid];rewind("revoked-query",mode)
    req(not trace(p)and not selected(p)and all(not x["source_proposal"]and not x["applied"]for x in mix(p)),"revoked query source authority/transport")
  # One of two independent factual observations revoked: native learned trace
  # still stored, but independent permit no longer valid. Input context remains
  # genuine for the unchanged training prompt; no relation answer authority.
  fr=writer.fact_registry.sources
  fact_recs=[r for r in fr._occ.values()if r.source_id=="fact-north archive-0-0"]
  req(len(fact_recs)==3,"fixed independent fact observation source")
  fr.revoke(fact_recs[0].occurrence_id);emit(dict(stage="revoke_fact",source=fact_recs[0].source_id,occurrence=fact_recs[0].occurrence_id))
  for mode in("context","fact"):
   p=panel((TRAIN[0],),"revoked-fact/"+mode,mode)[TRAIN[0]];rewind("revoked-fact",mode)
   req(not trace(p)and len(selected(p))==1 and len(mix(p))==1 and mix(p)[0]["source_proposal"]and mix(p)[0]["applied"],"fact revoke must withhold trace but keep actual input context")
  emit(dict(stage="terminal",status="MECHANICAL_COMPLETE_AUDIT_PENDING",seed=SEED,physical_train_ticks=40,rows=len(writer.rows),captures=writer.fact_bank.counts(),context_pairs=pair_results,acquisition_claim=False,release_permitted=False,final_owner=nr.digest(core),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(l);req(written<=350*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
