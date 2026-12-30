"""Exact shared natural-wake prefix and matched postwake outcome."""
import argparse,hashlib,json
from pathlib import Path
def read(p):
 H=hashlib.sha256();P={};blocks=[];callbacks=[];gates=[];t=None
 for l in p.open("rb"):
  H.update(l);r=json.loads(l)
  if r["stage"]=="panel":P[r["tag"],r["key"]]=r
  elif r["stage"]=="physical_receipt":blocks.append(r)
  elif r["stage"]=="actual_swr_callback":callbacks.append(r)
  elif r["stage"]in("wake_ready","wake_gate_observation"):gates.append(r)
  elif r["stage"]=="terminal":t=r
 return H.hexdigest(),P,blocks,callbacks,gates,t
def main():
 p=argparse.ArgumentParser();p.add_argument("debt",type=Path);p.add_argument("sensory",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 A,B=read(a.debt),read(a.sensory)
 assert A[2:5]==B[2:5] and len(A[2])==99 and len(A[3])==4
 fields=("actual","ranks","events","receipts","scoped","sidecar_after")
 keys=[k for k in A[1]if k[0]in("pre","post")];assert len(keys)==36 and all(all(A[1][k][f]==B[1][k][f]for f in fields)for k in keys)
 R={}
 for x in(A,B):
  t=x[5];P=x[1];pre={k for(tag,k),r in P.items()if tag=="pre"and r["exact"]};wake={k for(tag,k),r in P.items()if tag=="post"and r["exact"]};final={k for(tag,k),r in P.items()if tag=="debt"and r["exact"]}
  assert len(pre)==t["pre_exact"]and len(wake)==t["post_exact"]and len(final)==t["debt_exact"]and len(pre&final)==t["retained"]
  R[t["arm"]]=dict(raw_sha256=x[0],pre=len(pre),wake=len(wake),final=len(final),original_retained=len(pre&final),wake_retained=len(wake&final),wake_lost=len(wake-final),wake_recovered=len(final-wake),physical_ticks=t["physical_ticks"],postwake_physical_ticks=t["postwake_physical_ticks"],actual_teacher_ticks=t["postwake_train_ticks"],wake_ready=t["wake_ready_tick"],clock=t["clock"])
 assert all(R[x]["wake_ready"]==12818 and R[x]["clock"]==12858 and R[x]["postwake_physical_ticks"]==40 for x in R)
 assert R["debt"]["actual_teacher_ticks"]==40 and R["sensory"]["actual_teacher_ticks"]==0
 result=dict(status="EXACT_MATCHED_NATURAL_WAKE_PREFIX",physical_blocks_exact=99,actual_callback_receipts_exact=4,pre_and_wake_held_panels_exact=36,wake_gate=A[4][-1],arms=R,execution_permitted=False)
 with a.out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
 print(result)
if __name__=="__main__":main()
