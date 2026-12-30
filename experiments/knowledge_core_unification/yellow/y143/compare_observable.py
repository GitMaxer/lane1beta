"""Full actual stock source/held panel parity, cross-owner digest separately."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
TAGS=("A","B","rehearsal","training_probe-2","training_probe-pair-pre","training_probe-pair-post")
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def want(d):
 return d["stage"]in ("start","wave_anchor","risk_snapshot","projector_chain_anchor","selection")or(d["stage"]=="panel"and d["tag"]in TAGS)
def parse(rows):
 P={};W={};M={}
 for d in rows:
  st=d["stage"]
  if st=="panel":k=(d["tag"],d["key"]);assert k not in P;P[k]=dict(fields={f:sh(d[f])for f in FIELDS},owner=d["owner_after"])
  elif st=="wave_anchor":W[d["wave"]]=d
  else:assert st not in M;M[st]=d
 assert len(P)==198 and len(W)==7 and set(M)=={"start","risk_snapshot","projector_chain_anchor","selection"}
 return P,W,M
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("prior_manifest",type=Path);p.add_argument("prior_receipt",type=Path);p.add_argument("prior_pairs",type=Path);p.add_argument("current_pairs",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 before=json.loads(a.prior_receipt.read_text());prior=json.loads(a.prior_pairs.read_text());current=json.loads(a.current_pairs.read_text())
 assert prior["status"]==current["status"]=="INDEPENDENT_Y108_ACTUAL_SOURCE_PAIR_PARITY_PASS"and prior["raw_sha256"]==before["raw_sha256"]
 P,W,M=parse(selected(a.prior_manifest,a.prior_receipt,want));H=hashlib.sha256()
 def lines():
  for l in a.raw.open("rb"):
   H.update(l);d=json.loads(l)
   if want(d):yield d
 Q,V,N=parse(lines())
 assert H.hexdigest()==current["raw_sha256"]and M==N and all(all(W[i][k]==V[i][k]for k in W[i]if k!="owner")for i in W)and set(P)==set(Q)and all(P[k]["fields"]==Q[k]["fields"]for k in P)
 p0=prior["probe_records"];p1=current["probe_records"];assert len(p0)==len(p1)==72 and all(all(r[k]==s[k]for k in r if k!="owner")for r,s in zip(p0,p1))
 owner_pairs={ph:sum(r["owner"]==s["owner"]for r,s in zip(p0[ph*36:(ph+1)*36],p1[ph*36:(ph+1)*36]))for ph in (0,1)}
 d=dict(status="EXACT_Y143_OBSERVED_STOCK_BASELINE_PARITY_WITH_EXPLICIT_OWNER_DIGEST_CHECK",seed=prior["seed"],raw_sha256=H.hexdigest(),original_sha256=prior["raw_sha256"],initial_owner_exact=True,all_198_panel_fields_exact=True,full_panel_owner_equal={tag:sum(k[0]==tag and P[k]["owner"]==Q[k]["owner"]for k in P)for tag in TAGS},all_72_pair_nonowner_exact=True,paired_owner_exact=owner_pairs,wave_anchors_nonowner_exact=7,wave_owner_equal=sum(W[i]["owner"]==V[i]["owner"]for i in W),current_full_projector_exact=True,execution_permitted=False)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
