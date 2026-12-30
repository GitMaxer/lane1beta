"""Y108 native pair audit with selected original stock archive control."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y108"))
from audit_pairs import audit,held_digest
from selected_archive import selected
def control(manifest,receipt):
 r=json.loads(receipt.read_text());P={};t=None;count=0
 for d in selected(manifest,receipt,lambda q:q["stage"]=="terminal"or(q["stage"]=="panel"and q["tag"]in("A","B","rehearsal"))):
  count+=1
  if d["stage"]=="terminal":
   assert t is None;t=d
  else:
   k=d["tag"],d["key"];assert k not in P;P[k]=held_digest(d)
 assert t and t["status"]=="COMPLETE"and t["arm"]=="stock"and len(P)==90 and count==91
 return r["raw_sha256"],P,t
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 r=audit(a.raw,a.receipt,control_reader=lambda _:control(a.manifest,a.receipt))
 r["archived_control"]=dict(manifest=a.manifest.name,receipt=a.receipt.name,selected_rows=91,full_original_prior_exact=True,full_raw_redecoded=False,joined_zip_materialized=False,original_raw_materialized=False)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print({k:r[k]for k in ("status","seed","held_panel_parity","metrics","pre_ONSET_same_original_probe","archived_control")})
if __name__=="__main__":main()
