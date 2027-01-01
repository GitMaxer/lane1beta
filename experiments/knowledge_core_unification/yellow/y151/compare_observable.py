"""Exact independently observed pre-dose data; full cross-owner digest separately."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def want(d):
 return d["stage"]in ("start","wave_anchor","risk_snapshot","projector_chain_anchor","selection")or(d["stage"]=="panel"and d["tag"]in ("A","B","training_probe-2","training_probe-pair-pre"))
def parse(rows):
 P={};A={};start=None;ris=None;proj=None;selection=None
 for d in rows:
  s=d["stage"]
  if s=="panel":
   k=(d["tag"],d["key"]);assert k not in P
   P[k]=(dict((f,digest(d[f]))for f in FIELDS),d["owner_after"])
  elif s=="wave_anchor"and d["wave"]<=6:A[d["wave"]]=d
  elif s=="start":start=d
  elif s=="risk_snapshot":ris=d
  elif s=="projector_chain_anchor":proj=d
  elif s=="selection":selection=d
 assert len(A)==6 and len(P)==126 and start and ris and proj and selection
 return P,A,start,ris,proj,selection
def run(raw,manifest,receipt):
 r=json.loads(receipt.read_text());a=parse(selected(manifest,receipt,want));H=hashlib.sha256()
 def lines():
  for l in raw.open("rb"):
   H.update(l);d=json.loads(l)
   if want(d):yield d
 b=parse(lines());P,A,s,risk,w,sel=a;Q,B,t,risk2,w2,sel2=b
 assert s["seed"]==t["seed"]and s["owner"]==t["owner"]and all(v==t[k]for k,v in s.items()if k!="arm")and risk==risk2 and w==w2 and sel["selection_preheld"] and sel2["selection_preheld"]
 assert all(all(A[i][k]==B[i][k]for k in A[i]if k!="owner")for i in A)
 assert set(P)==set(Q)and all(P[k][0]==Q[k][0]for k in P)
 parity={tag:sum(k[0]==tag for k in P)for tag in ("A","B","training_probe-2","training_probe-pair-pre")}
 owners={tag:sum(k[0]==tag and P[k][1]==Q[k][1]for k in P)for tag in parity}
 return dict(status="EXACT_Y151_OBSERVED_BASELINE_PARITY_WITH_EXPLICIT_OWNER_DIGEST_CHECK",seed=s["seed"],raw_sha256=H.hexdigest(),original_sha256=r["raw_sha256"],initial_owner_exact=True,all_6_fields_exact_by_panel=parity,full_owner_digest_equal_by_panel=owners,wave_anchors_nonowner_exact=6,wave_owner_equal=sum(A[i]["owner"]==B[i]["owner"]for i in A),wave_owner_hashes=[dict(wave=i,original=A[i]["owner"],current=B[i]["owner"])for i in A],current_full_projector_exact=True,original_selected=sel["chosen"],current_selected=sel2["chosen"],execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.raw,a.manifest,a.receipt)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
