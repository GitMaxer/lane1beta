#!/usr/bin/env python3
"""Prospective seed2953 A96 only. Exact same native source/dose/receipt across four arms.
Stable type-bound source address is not general contextual memory or autonomous parser.
This is experimental; no default activation, no B, no fitted external W.
"""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import role_source_panel as rp
import stable_source_panel as sp
import stable_scoped_query as stable
import role_support_candidate as sc
import stable_preflight as mech
import scoped_query as old
import scoped_writer as sw
from acquired_position_runner import available
PINS={orig:"478453ac1209492079ffe2844840d9273074d8bc7c5e99499c5b63ac9ea0e42d",mech:"7a6b568e731c1b16055bcbfe9d8fc98e7b392d48be0dfa160bc76e4216818520",sp:"87bcaa6d99ea95e9e04b6e89ff2171c76915143d92dcb889c4fdc57f90c2afda",stable:"d7a7401cd25bc2d74dd19b128b13a63873863f98fce44e926c9d6e6252f09b85",sc:"84e4120cf75a364f5ee87c39d43919bcf5ff294e737fa779ad1250d8d91300d7"}
MODES=("stock","witness_geometry","stable_role","role_neutral")
SEED=2953
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def route(r):
 sc=r["scoped"]
 issued=[e for e in sc if e["stage"]=="scoped_selected_row" and e["authority"]]
 apical_calls=[e for e in sc if e["stage"]=="scoped_apical"]
 ap=[e for e in apical_calls if e["row"] is not None and e["trace_status"]=="unique"]
 cleanup=[e for e in sc if e["stage"]=="scoped_cleanup"]
 authority=any(e["authority"]for e in cleanup)
 grounded=len(issued)==1 and bool(ap)and all(x["row"]==issued[0]["row"]for x in ap)
 return dict(authority=authority,selected=issued,apical=ap,grounded=grounded,all_apical_position_grounded=grounded and len(ap)==len(apical_calls),cleanup=cleanup)
def pairs(rows,scoped):
 groups={}
 for k,r in rows.items():groups.setdefault(k.rsplit("-",2)[0],[]).append(r)
 req(all(len(p)==2 and {r["role"]for r in p}==set(rp.ROLES)for p in groups.values()),"complete fixed paired roles")
 return dict(pairs=len(groups),joint_exact=sum(all(r["exact"]is True for r in p)for p in groups.values()),
             joint_exact_source_authorized=sum(all(r["exact"]is True and route(r)["authority"]and route(r)["grounded"]for r in p)for p in groups.values())if scoped else None)
def run(a,emit):
 req(all(sha(Path(m.__file__).read_bytes())==h for m,h in(PINS|orig.PINS|mech.PINS).items()),"exact helper source guard")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<2400 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=sp.panel();decl,rows=mech.freeze(core,events);mapping={r['key']:r for r in rows};event_by_id={e.source_id:e for e in events};pin=nr.digest(core)
  req(core.chemistry.tick==0,"fresh native clock")
  emit(dict(stage="start",seed=SEED,mode=a.mode,source=orig.ar.RUNTIME,owner=pin,cases=rows,source_declaration=decl,prior_mechanical_seed=2947,no_autonomous_parser_claim=True,lexical_panel_reused_from_mechanical=True))
  if a.mode=="stock":query=None
  else:
   writer=sw.ScopedWriter(core,events)
   query=old.QueryController(core,writer,a.mode,emit)if a.mode=="witness_geometry"else stable.QueryController(core,writer,a.mode,emit)
  lex=[x for x in rows if x["split"]=="heldout"or x["split"]=="train"and x["template"]==0]
  req(len(lex)==16,"fixed train/heldout role evaluation panel")
  def panel(items,tag,mode=a.mode,controller=query):
   return orig.panel(core,Flat,items,ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=4)
  baseline=panel(lex,"stock-initial","stock",None)
  ah,body=orig.anchor(core,rows,decl,baseline,nr,SEED);emit(dict(stage="initial_anchor",sha256=ah,body=body))
  if a.mode!="stock":req(ah==a.stock_anchor_sha,"actual stock initial-only anchor mismatch")
  pre=baseline if a.mode=="stock"else panel(lex,"mode-initial")
  held_keys=[x["key"]for x in lex if x["split"]=="heldout"]
  if not all(pre[k]["exact"]is False and pre[k]["ranks"]and pre[k]["ranks"][0]["eventful"]for k in held_keys):
   emit(dict(stage="terminal",status="NOT_ACCEPTED",reason="heldout not initially genuine eventful wrong",training_started=False,release_permitted=False));return
  req(nr.digest(core)==pin and core.chemistry.tick==0 and (writer is None or len(writer.rows)==0),"before-training pristine owner exact")
  for wave in range(1,4):
   guard();scheduled=[mapping[e.source_id]for e in rp.schedule(events,wave)]
   result=orig.train_wave(core,Flat,scheduled,Pair,wave,a.mode,writer,query,emit,nr,guard)
   req(result["physical_ticks"]==320 and core.chemistry.tick==320*wave,"fixed exact native training dose")
  learned=panel(lex,"post-A");negative=panel([x for x in rows if x["split"]=="negative"],"negative")
  if query is not None:
   req(all(not route(r)["authority"]and not route(r)["selected"]and not route(r)["apical"]for r in negative.values()),"unsupported source got false scoped authority")
   if a.mode in ("stable_role","role_neutral"):
    req(all(e["geometry"]is None for r in negative.values()for e in route(r)["cleanup"]),"unsupported source got transformed")
  fam={s:{k:v for k,v in learned.items()if v["split"]==s}for s in("train","heldout")}
  summary={}
  for split,data in fam.items():
   role={}
   for which in rp.ROLES:
    subset=[r for r in data.values()if r["role"]==which]
    role[which]=dict(total=len(subset),exact=sum(r["exact"]is True for r in subset),source_authority=sum(route(r)["authority"]for r in subset)if query is not None else None,selected_native_apical=sum(route(r)["grounded"]for r in subset)if query is not None else None,all_apical_calls_grounded=sum(route(r)["all_apical_position_grounded"]for r in subset)if query is not None else None,exact_source_native=sum(r["exact"]is True and route(r)["authority"]and route(r)["grounded"]for r in subset)if query is not None else None)
   summary[split]=dict(roles=role,pairs=pairs(data,query is not None))
  # Source-only same-key context comparison; physical equality is measured,
  # not inferred from anchor or selected row. Raw source bytes retained.
  groups={}
  for k,r in learned.items():
   if query is not None:
    e=event_by_id[k];rec=writer.receipts[(k,e.selected())]
    d=route(r);geo=[x["geometry"]for x in d["cleanup"]if x["geometry"] is not None]
    row=dict(key=k,split=r["split"],role=e.requested_role,geometry=geo,authority=d["authority"],native_apical=d["grounded"],all_apical_calls_grounded=d["all_apical_position_grounded"],selected_rows=[x["row"]for x in d["selected"]],source_scores=[dict(telemetry=x["actual_resonance"],detached_native_support=x.get("support_check"))for x in d["cleanup"]],first_feature_sha=next((x["feature_sha256"]for x in r["ranks"]if x["position"]==0 and x["eventful"]),None),first_score_sha=next((x["score_f32_sha256"]for x in r["ranks"]if x["position"]==0 and x["eventful"]),None),exact=r["exact"])
    groups.setdefault(rec.key,[]).append(row)
  if query is not None:
   req(len(groups)==8 and all(len(g)==2 and {r["split"]for r in g}=={"train","heldout"}for g in groups.values()),"complete same-key context comparison")
   for key,g in groups.items():
    emit(dict(stage="context_pair",key=key,rows=g,first_feature_exact_equal=g[0]["first_feature_sha"]is not None and g[0]["first_feature_sha"]==g[1]["first_feature_sha"],first_score_exact_equal=g[0]["first_score_sha"]is not None and g[0]["first_score_sha"]==g[1]["first_score_sha"]))
  strict=all(r["exact"]is True for r in learned.values())
  source_gate=(all(route(r)["authority"]and route(r)["grounded"]for r in learned.values())if query is not None else None)
  same_key_rows=(all(len(writer.scope.eligible_rows(writer.ro,writer.rows,writer.receipts[(k,event_by_id[k].selected())]))==1 for k in learned)if writer is not None else None)
  emit(dict(stage="terminal",status="COMPLETE",seed=SEED,mode=a.mode,strict_A16=strict,strict_source_scope=source_gate,strict_grounded_A16=(strict and source_gate)if query is not None else None,same_key_single_row=same_key_rows,source_rows=len(writer.rows)if writer is not None else None,summary=summary,train_exact=sum(r["exact"]is True for r in fam["train"].values()),heldout_exact=sum(r["exact"]is True for r in fam["heldout"].values()),final_owner=nr.digest(core),physical_train_ticks=960,B_started=False,release_permitted=False,wall_s=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--stock-anchor-sha");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 req((a.mode=="stock"and a.stock_anchor_sha is None)or(a.mode!="stock"and isinstance(a.stock_anchor_sha,str)and len(a.stock_anchor_sha)==64),"actual initial-only stock anchor")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(l);req(written<=350*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except sw.AdmissionAbstention as e:emit(dict(stage="terminal",status="NOT_ACCEPTED",reason=str(e),discarded_disposable_owner=True,release_permitted=False))
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
