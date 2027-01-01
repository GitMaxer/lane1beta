"""Compare independently qualified native rehearsal receipts, not live inference."""
import argparse,json
from pathlib import Path
def run(root,seed):
 arms=("stock","teacher_trust","read_aligned");R={}
 for arm in arms:
  a=json.load(open(root/f"{seed}-{arm}.chain.json"));b=json.load(open(root/f"{seed}-{arm}.receipts.json"));c=json.load(open(root/f"{seed}-{arm}.archive.json"))
  assert a["status"]=="INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS"and b["status"]=="INDEPENDENT_Y86_FULL_REHEARSAL_AUDIT_PASS"and c["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"
  assert a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"]and b["raw_bytes"]==c["raw_bytes"]and a["seed"]==b["seed"]==seed and a["arm"]==b["arm"]==arm
  R[arm]=dict(chain=a,receipts=b,archive=c)
 b=R["stock"]["receipts"]
 for arm,v in R.items():
  r=v["receipts"];assert r["baseline_evidence_sha"]==b["baseline_evidence_sha"] and r["full_w_sha"]==b["full_w_sha"] and r["chosen"]==b["chosen"] and r["B"]==b["B"] and r["A_exact"]==b["A_exact"] and r["training_ticks"]==b["training_ticks"]==1200
 return dict(status="EXACT_MATCHED_Y86_NATIVE_COHORT",seed=seed,baseline_evidence_sha=b["baseline_evidence_sha"],arms=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.root,a.seed)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print({k:v["receipts"]["final"]for k,v in d["arms"].items()})
if __name__=="__main__":main()
