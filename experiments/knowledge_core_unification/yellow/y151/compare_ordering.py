"""Exact native two schedule controls, with separate timestamp comparison anchors."""
import argparse,hashlib,json
from pathlib import Path
from compare_observable import parse,want
def read(path):
 H=hashlib.sha256();F=[];P={};R={};T={};G=None;t=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if want(d):F.append(d)
  if st=="panel"and d["tag"]in ("B","rehearsal"):P[d["tag"],d["key"]]=d
  elif st=="paired_source_probe"and d["phase"]=="pre":R[d["source"]]=d
  elif st=="current_global_snapshot":G=d
  elif st=="comparison_anchor":assert d["label"]not in T;T[d["label"]]=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and len(P)==72 and len(R)==36 and G and set(T)=={"initial","predose",*(f"wave{i}"for i in range(1,7))}
 return H.hexdigest(),parse(F),P,R,T,G,t
def main():
 p=argparse.ArgumentParser();p.add_argument("historical",type=Path);p.add_argument("optimal",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 h,A,P,R,T,G,t=read(a.historical);j,B,Q,S,U,J,u=read(a.optimal)
 x,W,st,risk,w,sel=A;y,V,st2,risk2,w2,sel2=B
 assert t["seed"]==u["seed"]==3809 and t["arm"]=="historical_sorted"and u["arm"]=="optimal_replaced"and t["physical_ticks"]==u["physical_ticks"]==1200
 assert st["owner"]==st2["owner"]and risk==risk2 and w==w2 and G["source_feature_sha"]==J["source_feature_sha"]and G["optimum"]==J["optimum"] and G["current_greedy"]==J["current_greedy"]
 assert all(all(W[i][k]==V[i][k]for k in W[i]if k!="owner")for i in W)and set(x)==set(y)and all(x[k][0]==y[k][0]for k in x)
 pairs_fields={k:sum(R[s][k]==S[s][k]for s in R)for k in next(iter(R.values()))};assert all(v==36 for k,v in pairs_fields.items()if k!="owner")
 compare={}
 for label in T:
  a0,b0=T[label],U[label]
  assert a0["schema"]==b0["schema"]=="Y152_EXPLICIT_WALL_CLOCK_COMPARISON_ONLY"and a0["clock"]==b0["clock"]and a0["timestamp_count"]==b0["timestamp_count"]and a0["omitted_path_sha"]==b0["omitted_path_sha"]
  if label.startswith("wave"):
   i=int(label[4:]);assert a0["full_sha"]==W[i]["owner"]and b0["full_sha"]==V[i]["owner"]
  elif label=="initial":assert a0["full_sha"]==st["owner"]and b0["full_sha"]==st2["owner"]
  compare[label]=dict(full_equal=a0["full_sha"]==b0["full_sha"],timestamp_only_comparison_equal=a0["comparison_sha"]==b0["comparison_sha"],timestamp_equal=a0["timestamp_sha"]==b0["timestamp_sha"],records=a0["timestamp_count"])
 base={k for ph,k in P if ph=="B"and P[ph,k]["exact"]};assert base=={k for ph,k in Q if ph=="B"and Q[ph,k]["exact"]}
 end={k for ph,k in P if ph=="rehearsal"and P[ph,k]["exact"]};end2={k for ph,k in Q if ph=="rehearsal"and Q[ph,k]["exact"]}
 out=dict(status="EXACT_Y151_NATIVE_SOURCE_ORDER_COHORT",seed=3809,historical_raw_sha256=h,optimal_raw_sha256=j,all126_panel_fields_exact=True,all126_panel_owner_equal=sum(x[k][1]==y[k][1]for k in x),paired_pre_field_parity=pairs_fields,comparison_anchors=compare,B=len(base),historical_final=len(end),optimal_final=len(end2),historical_retained=len(base&end),optimal_retained=len(base&end2),optimal_unique_gain=sorted(end2-end),optimal_unique_loss=sorted(end-end2),historical_order=sel["chosen"],optimal_order=sel2["chosen"],execution_permitted=False)
 with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 print(out)
if __name__=="__main__":main()
