"""Actual common-time full-W vs shortlist paired native result."""
import argparse,hashlib,json
from pathlib import Path
def read(p):
 H=hashlib.sha256();P={};chunks=[];W=None;t=None;initial=None
 for l in p.open("rb"):
  H.update(l);r=json.loads(l)
  if r["stage"]=="start":initial=r["owner"]
  elif r["stage"]=="panel":P[r["tag"],r["key"]]=r
  elif r["stage"]=="full_projector_chunk":chunks.append(r["weight"]["sha256"])
  elif r["stage"]=="risk_snapshot":W=r["projector_sha"]
  elif r["stage"]=="terminal":t=r
 return H.hexdigest(),P,chunks,W,t,initial
def main():
 p=argparse.ArgumentParser();p.add_argument("short",type=Path);p.add_argument("full",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 A,B=read(a.short),read(a.full);assert A[2]==B[2]and len(A[2])==13 and A[3]==B[3]and A[5]==B[5]and A[4]["chosen"]==B[4]["chosen"] and set(A[1])==set(B[1]) and len(A[1])==90
 fields=("actual","ranks","events","receipts","scoped","sidecar_after")
 counts={f:sum(A[1][k][f]==B[1][k][f]for k in A[1])for f in fields}
 assert all(x==90 for x in counts.values())
 r=dict(status="EXACT_MATCHED_ACTUAL_REHEARSAL_CHOICES_AND_SCOPED_OUTPUT",short_sha=A[0],full_sha=B[0],actual_W_sha=A[3],full_chunks_exact=13,scoped_panels_exact=counts,whole_owner_panels_equal=sum(A[1][k]["owner_after"]==B[1][k]["owner_after"]for k in A[1]),actual_chosen=A[4]["chosen"],B=A[4]["B"],final=A[4]["final"],execution_permitted=False)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r)
if __name__=="__main__":main()
