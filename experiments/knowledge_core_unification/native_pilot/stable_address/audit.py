#!/usr/bin/env python3
"""Independent read-only audit for stable source-role mechanical native preflight."""
import argparse,base64,hashlib,json
from collections import Counter
import math
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("raw");a=p.parse_args()
 h=hashlib.sha256();rows=[]
 with open(a.raw,"rb")as f:
  for l in f:h.update(l);rows.append(json.loads(l))
 req(rows[0]["stage"]=="start" and rows[0]["seed"]==2947 and rows[-1]["stage"]=="terminal","exact actual cohort terminal")
 start=rows[0];term=rows[-1]
 if term["status"]!="MECHANICAL_COMPLETE":
  print(json.dumps(dict(status="NOT_QUALIFIED",raw_sha=h.hexdigest(),terminal=term,stage_counts=Counter(r["stage"]for r in rows)),sort_keys=True));return
 panels=[r for r in rows if r["stage"]=="panel"];writes=[r for r in rows if r["stage"]=="scoped_ca3_write"];traces=[r for r in rows if r["stage"]=="scoped_native_trace"];actual=[r for r in rows if r["stage"]=="ca3_write"];train=[r for r in rows if r["stage"]=="training"]
 req(len(writes)==len(traces)==len(actual)==4 and len(train)==1 and train[0]["physical_ticks"]==40 and train[0]["expected_positions"]==8 and train[0]["scored"]+train[0]["eventless"]==8,"actual source writes/train schedule")
 req({r["row"]for r in writes}==set(range(4)) and len({tuple(r["key"])for r in writes})==4 and all(r["admission"]=="APPEND"for r in writes),"distinct role-address native rows")
 for w,t,v in zip(writes,traces,actual):
  req(w["source"]==t["source"]==v["key"]and w["row"]==t["row"]==v["selected"]and t["status"]=="unique","actual source/native trace join")
  req(w["input_stimulus_ids"]==v["stimulus_ids"]and w["training_response_content_ids"]==v["response_content_ids"],"actual native writer source join")
 for w0,w1 in zip(writes,writes[1:]):req(w0["bank_after"]==w1["bank_before"],"exact CA3 write chain")
 anchor=next(r for r in rows if r["stage"]=="initial_anchor")
 req(sha(json.dumps(anchor["body"],sort_keys=True,separators=(",",":"),allow_nan=False).encode())==anchor["sha256"]and anchor["body"]["owner"]==start["owner"],"exact initial stock anchor")
 out={};anchors={};context={};physical={};source_scores=[];geometry_count=0
 for r in panels:
  tag=r["tag"];key=r["key"];req(r["actual"]["physical_ticks"]==sum(e["stage"]=="physical"for e in r["events"]),"actual physical count")
  req(all(x["full_vocabulary_count"]==50257 for x in r["ranks"]if x["eventful"]),"full vocab")
  out.setdefault(tag,[]).append(r)
  sc=r["scoped"];clean=[e for e in sc if e["stage"]=="scoped_cleanup"];sel=[e for e in sc if e["stage"]=="scoped_selected_row"and e["authority"]];ap=[e for e in sc if e["stage"]=="scoped_apical"and e["row"]is not None]
  if tag in("trained","untrained-wrapper","untrained-partner-wrapper"):
   req(len(sel)==1 and ap and all(x["row"]==sel[0]["row"]and x["trace_status"]=="unique"for x in ap),"source selected+actual apical route")
   row=sel[0]["row"];req(any(e["authority"]and e["row"]==row and e["actual_resonance"]>=.25 for e in clean),"unchanged native primary gate")
   for e in clean:
    g=e["geometry"]
    req(g is not None and g["role"]==r["role"] and g["angle"]==1/16 and abs(g["actual_anchor_cosine"]-math.cos(1/16))<2e-6 and g["mixed_q"]==e["actual_q_sha"],"actual source geometry")
    anchors.setdefault(row,set()).add(g["anchor"]);context.setdefault(row,set()).add(g["context_residual"]);geometry_count+=1
    if e["authority"]:source_scores.append(e["actual_resonance"])
   rs=[x["feature_sha256"]for x in r["ranks"]if x["eventful"]];physical.setdefault(row,[]).append((tag,key,rs))
  elif tag in("unsupported","revoked"):
   req(not sel and not ap and all(not e["authority"]and e["geometry"]is None for e in clean),"no source transform or authority for unsupported/revoked")
 req({k:len(v)for k,v in out.items()}=={"off-reference":2,"off-repeat":2,"trained":4,"untrained-wrapper":4,"untrained-partner-wrapper":4,"unsupported":7,"revoked":3},"fixed actual endpoint inventory")
 req(all(r["owner_after"]==start["owner"]for k in("off-reference","off-repeat")for r in out[k]),"stock pristine owner returned")
 req(all(r["owner_after"]==term["final_owner"]for k in("trained","untrained-wrapper","untrained-partner-wrapper","unsupported","revoked")for r in out[k]),"exact actual post owner returned")
 req(len(anchors)==4 and all(len(x)==1 for x in anchors.values()),"same-key role anchor stable")
 req(term["rows"]==4 and term["physical_train_ticks"]==40 and term["known_authority"]==12 and not term["acquisition_claim"]and not term["release_permitted"],"mechanical only terminal")
 print(json.dumps(dict(status="INDEPENDENT_MECHANICAL_PASS",raw_sha=h.hexdigest(),initial_anchor=anchor["sha256"],train_ticks=40,eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),source_score_range=(min(source_scores),max(source_scores)),geometry_receipts=geometry_count,context_variants_per_row={i:len(x)for i,x in context.items()},raw_feature_sequences=physical,learned_outputs=term["learned_outputs"],no_acquisition_claim=True),sort_keys=True))
if __name__=="__main__":main()
