#!/usr/bin/env python3
"""Independent raw actual relation seed2959 audit. No native owner or writer."""
import argparse,base64,hashlib,json,math,struct
from collections import Counter,defaultdict
import torch
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(t,n):
 req(type(t)is dict and t["dtype"]=="float32"and t["shape"]==[n],"actual raw vector shape")
 b=base64.b64decode(t["b64"],validate=True);req(len(b)==4*n and sha(b)==t["sha256"],"actual raw vector SHA")
 v=struct.unpack("<"+str(n)+"f",b);req(all(map(math.isfinite,v)),"actual finite vector");return v
def typed(t,n):return data_sha256(torch.tensor(raw(t,n),dtype=torch.float32))
def score(r):
 b=base64.b64decode(r["score_f32_b64"],validate=True);req(len(b)==50257*4 and sha(b)==r["score_f32_sha256"],"actual raw full vocabulary")
 v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"actual finite scores")
 return v
def stages(rows,n):return [r for r in rows if r["stage"]==n]
def selected(rows):return [r for r in stages(rows,"relation_selected")if r["authority"]]
def trace(rows):return [r for r in stages(rows,"relation_apical")if r["trace_status"]=="unique"]
def check_mix(t,o):
 req(t["source"]==o["source"]and t["pos"]==o["pos"]and t["prefix"]==o["prefix"]and t["mode"]==o["mode"]and t["clock_before"]==o["clock_before"]and not t["target_input"]and not t["source_authority"]and not o["target_input"],"actual source-only transport/output join")
 x=raw(t["native_mesh"],64);y=raw(t["transported_mesh"],64);raw(t["actual_transmitted"],64);raw(o["actual_presented"],64)
 req(t["actual_transmitted"]==o["actual_presented"],"actual transported input physically presented")
 req(typed(t["native_mesh"],64)==t["native_mesh_sha"]and typed(t["transported_mesh"],64)==t["transported_mesh_sha"]and typed(t["actual_transmitted"],64)==t["actual_transmitted_sha"],"typed actual transport receipts")
 if t["source_proposal"]:
  req(t["context_residual"] is not None and typed(t["context_residual"],64)==t["context_sha"],"actual source residual bytes")
 else:req(t["context_residual"]is None and t["context_sha"]is None,"unsupported no source residual")
 if t["applied"]:
  nx=math.sqrt(sum(v*v for v in x));ny=math.sqrt(sum(v*v for v in y));co=sum(a*b for a,b in zip(x,y))/(nx*ny)
  req(t["source_proposal"]and abs(nx-ny)<=2e-6*max(1.,nx)and abs(co-math.cos(.125))<2e-6 and t["angle"]==.125,"actual matched context angle/norm")
 else:req(t["native_mesh"]==t["transported_mesh"]and t["angle"]==0.,"actual off/unsupported exact transport")
 req(o["physical_frame_ticks"]==list(range(t["clock_before"]+1,o["clock_after"]+1))and o["score_count"]==50257,"actual token physical frame ticks")
 vv=score(o);req(o["raw_winner"]==max(range(50257),key=vv.__getitem__),"actual raw score winner diagnostic")
 return vv
def check_clauses(events,scoped,cue_ids):
 obs=stages(events,"ca3_cleanup");cl=stages(scoped,"relation_cleanup");req(len(obs)==len(cl),"exact actual cleanup observation count")
 for o,c in zip(obs,cl):
  req(typed(o["q"],64)==c["raw_q_sha"]and typed(o["pole"],64)==c["selected_sha"],"actual raw clause query/selected tensor")
  if o["sdr"]is not None:req(typed(o["sdr"],2048)==c["actual_sdr_sha"],"actual clause SDR")
  if c["source_proposal"]:
   ids=c["actual_clause_ids"];req(cue_ids and ids is not None and any(tuple(ids[i:i+len(cue_ids)])==cue_ids for i in range(len(ids)-len(cue_ids)+1)),"actual cue literal retained in observed clause")
  else:req(not c["authority"],"unqualified clause native authority")

def audit(path):
 h=hashlib.sha256();inventory=Counter();rows=[];panels={}
 with open(path,"rb")as f:
  for line in f:
   h.update(line);x=json.loads(line);inventory[x["stage"]]+=1
   if x["stage"]=="panel":
    k=(x["tag"],x["key"]);req(k not in panels,"duplicate panel");panels[k]=x
   else:rows.append(x)
 req(len(stages(rows,"start"))==1 and len(stages(rows,"terminal"))==1,"one actual start/terminal")
 start=rows[0];terminal=rows[-1]
 if terminal["status"]!="MECHANICAL_COMPLETE_AUDIT_PENDING":return dict(status="NOT_QUALIFIED",raw_sha=h.hexdigest(),terminal=terminal,stage_counts=inventory)
 req(start["seed"]==terminal["seed"]==2959 and terminal["physical_train_ticks"]==40 and terminal["rows"]==2 and not terminal["acquisition_claim"]and not terminal["release_permitted"],"fixed actual mechanical scope")
 train=tuple(start["training"]);held=tuple(start["held"]);neg=tuple(start["negative"]);req(len(train)==len(held)==4 and len(neg)==6,"fixed source inventory")
 src={x["source_id"]:x for x in start["source_declaration"]};cases={x["key"]:x for x in start["cases"]};req(len(src)==len(cases)==54,"full fixed source inventory")
 ia=stages(rows,"initial_anchor")[0];req(sha(json.dumps(ia["body"],sort_keys=True,separators=(",",":"),allow_nan=False).encode())==ia["sha256"]and ia["body"]["owner"]==start["owner"],"actual canonical pristine anchor")
 tw=stages(rows,"relation_ca3_write");nw=stages(rows,"ca3_write");tr=stages(rows,"relation_native_trace");tq=stages(rows,"train_query");tt=stages(rows,"training")
 req(len(tw)==len(nw)==len(tr)==len(tq)==4 and len(tt)==1 and tt[0]["physical_ticks"]==40 and tt[0]["expected_positions"]==8 and tt[0]["scored"]+tt[0]["eventless"]==8,"actual source writer/schedule count")
 req(tuple(w["source"]for w in tw)==train and tuple(w["admission"]for w in tw)==("APPEND","MERGE","APPEND","MERGE")and tuple(w["row"]for w in tw)==(0,0,1,1),"two stable keys across actual context-dependent source")
 captured={};cue_by_name={}
 for a,b,c,q in zip(tw,nw,tr,tq):
  sid=a["source"];case=cases[sid];d=src[sid];req(sid==b["key"]==c["source"]==q["key"]and a["row"]==b["selected"]==c["row"],"actual source native writer/trace join")
  req(a["input_stimulus_ids"]==b["stimulus_ids"]and a["training_response_content_ids"]==b["response_content_ids"]==case["response_ids"]and c["actual_training_target_ids"]==case["response_ids"]+[50256],"actual training-only trace payload")
  req(case["response"].encode()not in d["prompt"].encode()and not set(case["response_ids"])&set(case["prompt_ids"]),"target absent from query raw and BPE")
  req(a["key"]==d["address"]and a["context"]==d["context"]["literal"]and c["context"]==a["context"]and c["fact_status"]=="QUALIFIED"and c["postwrite_source_score"]>=.25,"actual current source and postwrite detached support")
  req(c["status"]==("unique"if a["admission"]=="APPEND"else"ambiguous"),"original global native conflict semantics")
  req(typed(b["q"],64)==a["q_sha"],"actual original write q byte join")
  cue_by_name[d["cue"]["literal"]]=tuple(a["cue_ids"])
  captured[(tuple(a["key"]),a["context"],a["operation"])]=c["actual_training_target_ids"]
 for a,b in zip(tw,tw[1:]):req(a["bank_after"]==b["bank_before"]and a["side_after"]==b["side_before"],"exact native staged writer chain")
 req(len(captured)==4 and set(cue_by_name)=={"Mia","Ada"},"four actual captured fact contexts")
 # Cold source actual teacher positions, actual token output/input and writer
 # credit receipts ordered, no learned row authority claimed from source proposal.
 trans=stages(rows,"relation_token_transport");outs=stages(rows,"relation_token_result");writers=stages(rows,"writer");apical=stages(rows,"relation_apical")
 req(len(trans)==len(outs)==len(writers)==len(apical)==8,"actual cold token/credit inventory")
 tc=[];train_clauses=defaultdict(list)
 for x in stages(rows,"relation_cleanup"):train_clauses[x["source"]].append(x)
 for q in tq:check_clauses(q["events"],train_clauses[q["key"]],cue_by_name[src[q["key"]]["cue"]["literal"]])
 for t,o,w,a in zip(trans,outs,writers,apical):
  v=check_mix(t,o);r=w["receipt"];sid=t["source"];expected=cases[sid]["response_ids"]+[50256]
  req(t["mode"]=="context"and t["source_proposal"]and t["applied"]and a["trace_status"]!="unique"and o["score_channel"]=="spiking","actual source-only cold context, trace withheld")
  req(t["pos"]==r["position"]and t["prefix"]==expected[:t["pos"]]and r["target"]==expected[t["pos"]]and o["physical_frame_ticks"]==r["ticks"],"actual native teacher/prefix/credit/physical join")
  req(w["lesson_id"].endswith("-"+sid),"actual writer source")
  if not r["scored"]:req(r["matrix_before"]==r["matrix_after"]and r["w_before"]==r["w_after"],"eventless writer changed")
  tc.append(dict(source=sid,pos=t["pos"],actual_teacher_rank=1+sum(x>v[r["target"]]for x in v)if o["eventful"]else None,eventful=o["eventful"],scored=r["scored"],applied_norm=r["actual_applied_norm"],physical_ticks=o["physical_frame_ticks"]))
 pa=stages(rows,"post_anchor")[0];req(pa["owner"]==terminal["final_owner"]and pa["clock"]==40 and pa["global_trace_status"]==["ambiguous","ambiguous"]and pa["fact_counts"]["events"]==pa["fact_counts"]["facts"]==4,"actual post anchor")
 expected={"off-reference":2,"off-repeat":2,**{"known/"+m:8 for m in("off","context","sham","fact")},**{"negative/"+m:6 for m in("context","fact")},**{"revoked-query/"+m:2 for m in("context","fact")},**{"revoked-fact/"+m:1 for m in("context","fact")}}
 req(Counter(k[0]for k in panels)==expected,"fixed actual panel inventory")
 fields=("owner","W","clock","bank","sidecar","fact_counts","index_counts","native_trace")
 rew=stages(rows,"rewind");req(len(rew)==12 and all(all(x[f]==pa[f]for f in fields)for x in rew),"actual native owner and memory rewind")
 req(len(stages(rows,"revoke_query"))==2 and len(stages(rows,"revoke_fact"))==1,"actual fixed source revocations")
 recs={};known_authorized=0;negative=0
 for (tag,k),r in panels.items():
  rr=r["ranks"];rc=r["receipts"];req(len(rr)==len(rc)==1 and rr[0]["position"]==rc[0]["position"]==0 and rr[0]["prefix"]==rc[0]["prefix"]==[],"actual first native decision")
  v=score(rr[0]);req(rr[0]["eventful"]==rc[0]["eventful"]and (not rr[0]["eventful"]or rr[0]["winner"]==rc[0]["argmax"]==max(range(50257),key=v.__getitem__)),"actual full-vocab native event/winner")
  if rr[0]["eventful"]and rr[0]["target"]is not None:req(rr[0]["rank"]==1+sum(x>v[rr[0]["target"]]for x in v),"actual native target rank")
  phy=stages(r["events"],"physical");req(phy and len(phy)==r["actual"]["physical_ticks"]and [x["tick"]for x in phy]==list(range(phy[0]["before"]+1,phy[-1]["tick"]+1)),"actual full physical clock")
  ds=stages(r["events"],"decoder_component");req(len(ds)==1 and ds[0]["pos"]==0 and ds[0]["prefix"]==[],"native first decoder receipt");dec=ds[0];raw(dec["read"],516);raw(dec["presented"],64)
  if tag in("off-reference","off-repeat"):
   req(r["owner_after"]==start["owner"]and not r["scoped"],"pristine original stock return")
   if tag=="off-reference":
    p=panels["off-repeat",k];req(all(r[f]==p[f]for f in("actual","ranks","receipts","events","owner_after")),"actual pristine stock repeat parity")
   continue
  req(r["owner_after"]==pa["owner"]and r["sidecar_after"]==pa["sidecar"],"actual post native owner and sidecar restore")
  sc=r["scoped"];check_clauses(r["events"],sc,cue_by_name.get(src[k]["cue"]["literal"],()))
  t=stages(sc,"relation_token_transport");o=stages(sc,"relation_token_result");sel=selected(sc);a=trace(sc);cu=stages(sc,"relation_apical_cue")
  req(len(t)==len(o)==1,"actual single causal relation token")
  vv=check_mix(t[0],o[0])
  req(o[0]["score_channel"]=="mesh_decoder"and o[0]["score_f32_sha256"]==rr[0]["score_f32_sha256"]and o[0]["actual_presented"]==dec["presented"],"actual free full score/presented input join")
  tokphy=[x for x in phy if not x["prep"]];req(tokphy and [x["tick"]for x in tokphy]==o[0]["physical_frame_ticks"]and all(x["input"]==dec["presented"]for x in tokphy),"actual context entered physiological windows")
  mode=tag.rsplit("/",1)[1]
  if tag.startswith("known/"):
   req(len(sel)==1 and t[0]["source_proposal"]and t[0]["applied"]==(mode!="off"),"known current source role and context")
   if mode=="fact":
    d=src[k];key=(tuple(d["address"]),d["context"]["literal"],d["operation"]);payload=captured[key]
    req(len(a)==1 and a[0]["row"]==sel[0]["row"]and a[0]["trace_sha"]==data_sha256(payload) and a[0]["prefix"]==[]and a[0]["pos"]==0 and not a[0]["onset_target_injected"],"actual fact slot stored native trace not external answer")
    req(len(cu)==1 and cu[0]["onset_source_pole_only"]and cu[0]["cue_sha"]==sel[0]["selected_sha"],"actual onset apical cue source pole only")
    known_authorized+=1
   else:req(not a and all(x["cue_sha"]is None for x in cu),"response trace withheld in native control")
  elif tag.startswith("negative/"):
   req(not a,"negative actual relation got trace")
   if k not in("neg-conflicting-relation","neg-missing-relation"):req(not sel and not t[0]["source_proposal"]and not t[0]["applied"],"invalid source got row/context")
   negative+=1
  elif tag.startswith("revoked-query/"):req(not a and not sel and not t[0]["source_proposal"]and not t[0]["applied"],"revoked query authority/transport")
  elif tag.startswith("revoked-fact/"):req(not a and len(sel)==1 and t[0]["source_proposal"]and t[0]["applied"],"revoked fact no trace, input context preserved")
  recs[tag,k]=dict(row=sel[0]["row"]if sel else None,feature=rr[0]["feature_sha256"]if rr[0]["eventful"]else None,score=rr[0]["score_f32_sha256"]if rr[0]["eventful"]else None,presented=dec["presented"]["sha256"],native_mesh=t[0]["native_mesh"]["sha256"],residual=t[0]["context_sha"],winner=rr[0]["winner"]if rr[0]["eventful"]else None)
 req(known_authorized==8 and negative==12,"actual known fact and negative coverage")
 for k in train+held:
  q=[recs["known/"+m,k]for m in("off","context","sham")]
  req(len({r["row"]for r in q})==len({r["native_mesh"]for r in q})==len({r["residual"]for r in q})==1,"same source/native base/residual across physical controls")
 results=[]
 for a,b in((train[0],train[1]),(train[2],train[3]),(held[0],held[1]),(held[2],held[3])):
  modes={}
  for m in("off","context","sham","fact"):
   x,y=recs["known/"+m,a],recs["known/"+m,b];req(x["row"]==y["row"]and x["residual"]!=y["residual"],"same native row distinct input context")
   modes[m]=dict(same_row=x["row"],input_distinct=x["presented"]!=y["presented"],read_distinct=x["feature"]!=y["feature"]if x["feature"] is not None and y["feature"]is not None else None,score_distinct=x["score"]!=y["score"]if x["score"]is not None and y["score"]is not None else None)
  results.append(dict(pair=[a,b],modes=modes))
 req(results==terminal["context_pairs"],"independent exact native context pair summary")
 gate=all(all(p["modes"]["context"][f] is True and p["modes"]["off"][f] is False and p["modes"]["sham"][f] is False for f in("input_distinct","read_distinct","score_distinct"))for p in results)
 return dict(status="MECHANICAL_AUDIT_PASS_CONTEXT_GATE"if gate else"MECHANICAL_AUDIT_PASS_CONTEXT_GATE_NOT_MET",raw_sha=h.hexdigest(),actual_panels=len(panels),physical_train_ticks=40,eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels.values()),actual_captured_facts=4,known_fact_authorized=known_authorized,actual_teacher_positions=tc,context_pairs=results,negative_panels=negative,actual_free_continuation_observed=False,acquisition_claim=False,release_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw");a=p.parse_args();print(json.dumps(audit(a.raw),sort_keys=True,allow_nan=False))
if __name__=="__main__":main()
