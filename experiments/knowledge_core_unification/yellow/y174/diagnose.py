"""Actual native archived teacher sequence and physical transport contrasts."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import dec
from selected_archive import selected
NAMES={"historical_greedy":("y108","3809-stock"),"historical_sorted":("y151","3809-historical_sorted"),"optimal_slots":("y151","3809-optimal_replaced"),"optimal_sorted":("y140","3809-global_q6")}
PAIRS=(("historical_greedy","historical_sorted","order_historical"),("optimal_slots","optimal_sorted","order_optimal"),("historical_greedy","optimal_slots","subset_slots"),("historical_sorted","optimal_sorted","subset_sorted"))
def cosine(x,y):
 n=np.linalg.norm(x)*np.linalg.norm(y)
 return float(x@y/n)if n>0 else None
def want(d):
 return d["stage"]in("projector_chain_anchor","all_rival_probe","selection","relation_token_transport","relation_token_result","relation_apical","relation_apical_cue","margin_guard","writer","native_pair_credit","terminal")
def load(folder,stem):
 b=ROOT/folder/"evidence"/stem
 man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text())
 assert proof["status"]in("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS")and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]
 Q={};A=None;T=None;R=None;ap=None;cue=None;m=None;E={};S=None;t=None;last=None
 for d in selected(man,rec,want):
  st=d["stage"]
  if st=="selection":S=d
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe"and d["source"]not in Q;Q[d["source"]]=dec(d["feature"]).astype(np.float64)
  elif st=="projector_chain_anchor":assert A is None;A=d;last=d["weight_sha"];T=R=ap=cue=m=None
  elif st=="terminal":t=d
  elif A is not None:
   if st=="relation_token_transport":T=d
   elif st=="relation_token_result":R=d
   elif st=="relation_apical":ap=d
   elif st=="relation_apical_cue":cue=d
   elif st=="margin_guard":m=d
   elif st=="writer":
    r=d["receipt"];assert d["wave"]==7 and d["lesson_id"].startswith("wave7-")
    sid=r["lesson_id"].split("-",2)[2];pos=r["position"];key=(sid,pos)
    assert key not in E and T and R and ap and cue and T["source"]==R["source"]==ap["source"]==cue["source"]==sid and T["pos"]==R["pos"]==ap["pos"]==cue["pos"]==pos and R["eventful"]==r["scored"]and r["w_before"]==last
    assert T["target_input"] is False and R["target_input"] is False and ap["onset_target_injected"]is False
    raw=base64.b64decode(R["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==R["score_f32_sha256"]
    scores=np.frombuffer(raw,np.float32);j=r["target"];target=float(scores[j]);tmp=scores.copy();tmp[j]=-np.inf
    field=dict(source=sid,position=pos,lesson_id=r["lesson_id"],index=int(r["lesson_id"].split("-")[1]),eventful=r["scored"],score_sha=R["score_f32_sha256"],raw_winner=R["raw_winner"],target=j,target_margin=target-float(tmp.max()),clock_before=R["clock_before"],clock_after=R["clock_after"],frame_ticks=R["physical_frame_ticks"],zonal=[x["final_zonal_event"]for x in R["window_receipts"]],W_before=r["w_before"],W_after=r["w_after"],mesh_applied=r["mesh_applied"],temporal_applied=r["temporal_applied"],W_applied=r["w_applied"],source_authority=T["source_authority"],transport_sha=T["actual_transmitted_sha"],apical_trace=ap["trace_sha"],cue_sha=cue["cue_sha"],context_sha=T["context_sha"])
    arrays={k:dec(T[k]).astype(np.float64)for k in("actual_transmitted","native_mesh","transported_mesh","context_residual")}
    if r["scored"]:
     assert m and m["lesson_id"]==r["lesson_id"]and m["role"]==r["role"]and m["teacher_w_before"]==r["w_before"]
     field.update(teacher_sha=m["feature"]["sha256"],projected_sha=m["projected"]["sha256"],error_sha=m["native_error_sha"],gain=m["gain"])
     arrays["teacher"]=dec(m["feature"]).astype(np.float64);arrays["projected"]=dec(m["projected"]).astype(np.float64)
    else:assert m is None and r["w_before"]==r["w_after"]
    E[key]=(field,arrays);last=r["w_after"];T=R=ap=cue=m=None
 assert t["status"]=="COMPLETE"and len(Q)==36 and len(E)==24 and sum(v[0]["eventful"]for v in E.values())==proof["chain_updates"]and S["chosen"]==t["chosen"]
 assert all(E[k,p][0]["index"]==i for i,k in enumerate(S["chosen"])for p in(0,1))
 return dict(Q=Q,E=E,chosen=S["chosen"],W0=A["weight_sha"],raw=proof["raw_sha256"],actual=t["final"]["all"])
def compare(a,b):
 assert a["W0"]==b["W0"]and a["Q"].keys()==b["Q"].keys()and all(np.array_equal(a["Q"][k],b["Q"][k])for k in a["Q"])
 I,J=a["chosen"],b["chosen"];prefix=0
 for i,j in zip(I,J):
  if i!=j:break
  prefix+=1
 fields=[];row=[]
 for k in sorted(set(I)&set(J)):
  for pos in(0,1):
   x,X=a["E"][k,pos];y,Y=b["E"][k,pos]
   codes={q:x[q]==y[q]for q in x if q in y}
   ar={q:dict(exact=np.array_equal(X[q],Y[q]),cos=cosine(X[q],Y[q]),dist=float(np.linalg.norm(X[q]-Y[q])))for q in X if q in Y}
   first=x["index"]<prefix
   if first:
    assert x["index"]==y["index"]and all(codes.values())and all(v["exact"]for v in ar.values())
   row.append(dict(source=k,position=pos,index_a=x["index"],index_b=y["index"],predecessor_a=I[x["index"]-1]if x["index"] else None,predecessor_b=J[y["index"]-1]if y["index"] else None,prefix=first,events=[x["eventful"],y["eventful"]],fields_exact=codes,arrays=ar,teacher_to_source_a=cosine(X["teacher"],a["Q"][k])if "teacher"in X and pos==0 else None,teacher_to_source_b=cosine(Y["teacher"],b["Q"][k])if "teacher"in Y and pos==0 else None,teacher_margin_a=x["target_margin"],teacher_margin_b=y["target_margin"],mesh_credit_a=x["mesh_applied"],mesh_credit_b=y["mesh_applied"],temporal_credit_a=x["temporal_applied"],temporal_credit_b=y["temporal_applied"]))
 select=[v for v in row if not v["prefix"]]
 def mean(z):return float(np.mean(z))if z else None
 summary={q:dict(n=sum(q in v["arrays"]for v in select),exact=sum(q in v["arrays"]and v["arrays"][q]["exact"]for v in select),mean_cos=mean([v["arrays"][q]["cos"]for v in select if q in v["arrays"]and v["arrays"][q]["cos"]is not None]),mean_distance=mean([v["arrays"][q]["dist"]for v in select if q in v["arrays"]]))for q in("actual_transmitted","native_mesh","transported_mesh","context_residual","teacher","projected")}
 return dict(prefix_lessons=prefix,prefix_positions=2*prefix,shared_sources=len(set(I)&set(J)),post_divergence_positions=len(select),post_divergence_event_status_changes=sum(v["events"][0]!=v["events"][1]for v in select),mean_teacher_to_source_a=mean([v["teacher_to_source_a"]for v in select if v["teacher_to_source_a"]is not None]),mean_teacher_to_source_b=mean([v["teacher_to_source_b"]for v in select if v["teacher_to_source_b"]is not None]),actual=a["actual"],candidate=b["actual"],summary=summary,rows=row)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 D={k:load(*v)for k,v in NAMES.items()};R=dict(raw_hashes={k:v["raw"]for k,v in D.items()},effects={name:compare(D[i],D[j])for i,j,name in PAIRS},execution_permitted=False)
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for k,v in R["effects"].items():print(k,{m:v[m]for m in("prefix_lessons","post_divergence_positions","post_divergence_event_status_changes","mean_teacher_to_source_a","mean_teacher_to_source_b","actual","candidate")},v["summary"])
if __name__=="__main__":main()
