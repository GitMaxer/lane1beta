#!/usr/bin/env python3
"""Fresh2947 mechanical source-role address pilot. No A96, no external W, no B."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import role_source_panel as rp
import stable_source_panel as sp
import stable_scoped_query as sq
import role_support_candidate as sc
import scoped_writer as sw
from acquired_position_runner import available
PINS={orig:"478453ac1209492079ffe2844840d9273074d8bc7c5e99499c5b63ac9ea0e42d",sp:"87bcaa6d99ea95e9e04b6e89ff2171c76915143d92dcb889c4fdc57f90c2afda",sq:"d7a7401cd25bc2d74dd19b128b13a63873863f98fce44e926c9d6e6252f09b85",sc:"84e4120cf75a364f5ee87c39d43919bcf5ff294e737fa779ad1250d8d91300d7"}
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def freeze(core,events):
 truth=sp.teacher_inventory();rows=[]
 for e in events:
  response=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));req(p and orig.ar.EOS not in p,"actual source BPE")
  out=tuple(core.encode_text(response))if response is not None else()
  if response is not None:req(out==(sp.NAME_IDS[sp.NAMES.index(response)],),"frozen exact response BPE")
  rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=response,response_ids=out,split=e.split,word=response,source_role=e.requested_role,template=e.template))
 req(len({r['prompt_ids']for r in rows})==27,"distinct actual BPE source")
 return rp.declaration(events),rows
def run(a,emit):
 req(all(sha(Path(m.__file__).read_bytes())==h for m,h in(PINS|orig.PINS).items()),"exact helper source guard")
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 seed=sp.SEED;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic();req(available()>=5033165,"resource start")
 def guard():req(time.monotonic()-start<900 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,"bounded fresh owner")
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=sp.panel();decl,rows=freeze(core,events);mapping={r['key']:r for r in rows};pin=nr.digest(core)
  req(core.chemistry.tick==0,"fresh native clock")
  emit(dict(stage="start",seed=seed,mode=a.mode,source=orig.ar.RUNTIME,owner=pin,cases=rows,source_declaration=decl,acquisition_claim=False))
  writer=sw.ScopedWriter(core,events);query=sq.QueryController(core,writer,a.mode,emit)
  def panel(keys,tag,mode=a.mode,controller=query,max_tokens=2):
   return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=max_tokens)
  stock=panel(sp.TRAIN[:2],"off-reference","stock",None,1)
  repeat=panel(sp.TRAIN[:2],"off-repeat","stock",None,1)
  req(all(all(stock[k][f]==repeat[k][f]for f in("actual","ranks","receipts","events","owner_after"))for k in stock),"disabled path parity")
  ah,body=orig.anchor(core,rows,decl,stock,nr,seed)
  emit(dict(stage="initial_anchor",sha256=ah,body=body))
  if a.mode=="role_neutral":req(ah==a.stock_anchor_sha,"paired pristine source anchor mismatch")
  req(nr.digest(core)==pin and len(writer.rows)==0 and core.chemistry.tick==0,"exact pristine owner")
  result=orig.train_wave(core,Flat,[mapping[k]for k in sp.TRAIN],Pair,1,a.mode,writer,query,emit,nr,guard)
  req(result['physical_ticks']==40 and core.chemistry.tick==40,"fixed actual native training clock")
  req(len(writer.rows)==4 and len({r.receipt.key for r in writer.rows})==4,"actual distinct role-key rows")
  trained=panel(sp.TRAIN,"trained")
  wrapped=panel(sp.WRAPPER,"untrained-wrapper")
  held=panel(sp.HELD_KNOWN,"untrained-partner-wrapper")
  unknown=panel(sp.HELD_UNKNOWN+sp.NEGATIVE,"unsupported")
  def authority(r):return any(e['stage']=="scoped_cleanup"and e['authority']for e in r['scoped'])
  def selected(r):return [e for e in r['scoped']if e['stage']=="scoped_selected_row"and e['authority']]
  def apical(r):return [e for e in r['scoped']if e['stage']=="scoped_apical"and e['row']is not None and e['trace_status']=="unique"]
  # Source-authority gate is independent of learned lexical/EOS.
  for family in(trained,wrapped,held):
   for k,r in family.items():
    event=writer.events[k];rec=writer.receipts[(k,event.selected())]
    eligible=writer.scope.eligible_rows(writer.ro,writer.rows,rec)
    req(len(eligible)==1 and authority(r) and len(selected(r))==1 and selected(r)[0]["row"]==eligible[0],"actual witnessed source authority/row gate")
  req(all(not authority(r)and not selected(r)and not apical(r)and all(e['geometry']is None for e in r['scoped']if e['stage']=='scoped_cleanup')for r in unknown.values()),"unsupported source got false authority")
  # Actual selected source row must reach the native apical trace in every known case.
  req(all(apical(r)and all(x["row"]==selected(r)[0]["row"]for x in apical(r))for fam in(trained,wrapped,held)for r in fam.values()),"actual explicit native apical trace gate")
  # Geometry/physical context not assumed preserved by hard recall. Emit exact
  # prior q, role anchor, partner context and selected source/physical hashes.
  for family_name,family in(("trained",trained),("wrapper",wrapped),("partner",held)):
   for k,r in family.items():
    geo=[e["geometry"]for e in r["scoped"]if e["stage"]=="scoped_cleanup"and e["geometry"] is not None]
    req(geo and all(g["role"]==writer.events[k].requested_role for g in geo),"actual source role geometry receipt")
    emit(dict(stage="support_summary",family=family_name,key=k,row=selected(r)[0]["row"],geometry=geo,source_scores=[(e["actual_resonance"],e["support_check"])for e in r["scoped"]if e["stage"]=="scoped_cleanup"],apical=apical(r),read_sha=[x["feature_sha256"]for x in r["ranks"]if x["eventful"]],exact=r["exact"]))
  revoke=sp.TRAIN[0];event=writer.events[revoke];rec=writer.receipts[(revoke,event.selected())]
  before_rows=len(writer.rows);writer.registry.revoke(rec.occurrence_id)
  revoked=panel((revoke,sp.WRAPPER[0],sp.HELD_KNOWN[0]),"revoked")
  req(len(writer.rows)==before_rows and all(not authority(r)and not selected(r)and not apical(r)and all(e['geometry']is None for e in r['scoped']if e['stage']=='scoped_cleanup')for r in revoked.values()),"revoked learned row source authority")
  def pair_out(f):
   pairs={}
   for k,r in f.items():pairs.setdefault(k.split("-giver-")[0].split("-receiver-")[0],[]).append(r)
   # Mechanical held-known includes just one role per event; pair count explicit.
   paired=[v for v in pairs.values()if len(v)==2]
   return dict(paired_events=len(paired),joint_exact=sum(all(x["exact"]is True for x in v)for v in paired),joint_exact_native_authorized=sum(all(x["exact"]is True and authority(x)and selected(x)and apical(x)for x in v)for v in paired))
  emit(dict(stage="terminal",status="MECHANICAL_COMPLETE",seed=seed,mode=a.mode,rows=len(writer.rows),physical_train_ticks=40,known_authority=12,unsupported_no_authority=7,revoked_no_authority=3,learned_outputs={k:sum(r["exact"]is True for r in f.values())for k,f in(("trained",trained),("wrapper",wrapped),("partner",held))},paired_outputs={k:pair_out(f)for k,f in(("trained",trained),("wrapper",wrapped),("partner",held))},acquisition_claim=False,release_permitted=False,final_owner=nr.digest(core),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--mode",choices=("stable_role","role_neutral"),required=True);p.add_argument("--stock-anchor-sha");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),"unique output")
 req((a.mode=="stable_role"and a.stock_anchor_sha is None)or(a.mode=="role_neutral"and isinstance(a.stock_anchor_sha,str)and len(a.stock_anchor_sha)==64),"actual paired stock anchor")
 written=0
 with a.out.open("x")as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(l);req(written<=350*1024**2,"evidence bound");f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
