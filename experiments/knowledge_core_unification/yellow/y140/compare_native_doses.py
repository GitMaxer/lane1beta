"""Actual q5/q6 same-owner pre-dose comparison, source selection and free speech."""
import argparse,hashlib,json
from pathlib import Path
from compare_observable import parse,want
def read(path):
 H=hashlib.sha256();F=[];P={};R={};G=None;D=None;t=None;raw_owner=None
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if want(d):F.append(d)
  if st=="panel"and d["tag"]in ("B","rehearsal"):
   k=d["tag"],d["key"];assert k not in P;P[k]=d
  elif st=="paired_source_probe"and d["phase"]=="pre":R[d["source"]]=d
  elif st=="current_global_snapshot":G=d
  elif st=="dose_padding":D=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and len(P)==72 and len(R)==36 and G and D
 return H.hexdigest(),parse(F),P,R,G,D,t
def main():
 p=argparse.ArgumentParser();p.add_argument("q5",type=Path);p.add_argument("q6",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 h,A,P,R,G,D,t=read(a.q5);j,B,Q,S,J,E,u=read(a.q6);x,anchors,st,risk,w,sel=A;y,anchors2,st2,risk2,w2,sel2=B
 assert t["seed"]==u["seed"]==3809 and t["arm"]=="global_q5"and u["arm"]=="global_q6"and t["physical_ticks"]==u["physical_ticks"]==1200
 assert t["train_ticks"]==1180 and u["train_ticks"]==1200 and D["sensory_ticks"]==20 and E["sensory_ticks"]==0 and len(D["records"])==2 and not E["records"]
 assert st["owner"]==st2["owner"] and risk==risk2 and w==w2 and G["source_feature_sha"]==J["source_feature_sha"] and G["current_greedy"]==J["current_greedy"] and G["projector_sha"]==J["projector_sha"]
 assert all(all(anchors[i][k]==anchors2[i][k]for k in anchors[i]if k!="owner")for i in anchors)
 assert set(x)==set(y) and all(x[k][0]==y[k][0]for k in x) and set(R)==set(S)
 # Exact in-run physical owner identity is reported, not assumed.
 pairs_fields={k:sum(R[s][k]==S[s][k]for s in R)for k in next(iter(R.values()))}
 assert all(v==36 for k,v in pairs_fields.items()if k!="owner")
 wave_owner_equal={str(i):anchors[i]["owner"]==anchors2[i]["owner"]for i in anchors}
 panel_owner_equal=sum(x[k][1]==y[k][1]for k in x)
 base={k for ph,k in P if ph=="B"and P[ph,k]["exact"]};assert base=={k for ph,k in Q if ph=="B"and Q[ph,k]["exact"]}
 end={k for ph,k in P if ph=="rehearsal"and P[ph,k]["exact"]};end2={k for ph,k in Q if ph=="rehearsal"and Q[ph,k]["exact"]}
 d=dict(status="EXACT_Y140_NATIVE_DOSE_COHORT_COMPARISON",seed=3809,q5_raw_sha256=h,q6_raw_sha256=j,initial_owner_equal=True,wave_owner_equal=wave_owner_equal,all126_panel_fields_exact=True,all126_panel_owner_equal=panel_owner_equal,paired_pre_field_parity=pairs_fields,whole_observed_predose_owner_equal=all(wave_owner_equal.values())and panel_owner_equal==126 and pairs_fields["owner"]==36,current_Q_exact=True,physical_ticks=1200,actual_train_ticks=[1180,1200],B=len(base),q5_final=len(end),q6_final=len(end2),q5_retained=len(base&end),q6_retained=len(base&end2),q5_recovered=sorted(end-base),q6_recovered=sorted(end2-base),q6_unique_gain=sorted(end2-end),q6_unique_loss=sorted(end-end2),q5_selected=sel["chosen"],q6_selected=sel2["chosen"],execution_permitted=False)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
