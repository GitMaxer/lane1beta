"""Exact matched qualified cohort, no live inference or promotion."""
import argparse,json
from pathlib import Path
def run(root,seed):
 arms=("stock","slab","ray","dose");R={}
 for arm in arms:
  a=json.load(open(root/f"{seed}-{arm}.chain.json"));b=json.load(open(root/f"{seed}-{arm}.receipts.json"));c=json.load(open(root/f"{seed}-{arm}.archive.json"))
  assert a["status"]=="INDEPENDENT_Y72_FULL_CHAIN_PASS"and b["status"]=="INDEPENDENT_Y72_RECEIPT_PASS"and c["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"
  assert a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"] and b["raw_bytes"]==c["raw_bytes"] and a["seed"]==b["seed"]==seed and a["arm"]==b["arm"]==arm
  R[arm]=dict(chain=a,receipts=b,archive=c)
 b=R["stock"]["receipts"]
 for arm,v in R.items():
  r=v["receipts"];a=v["chain"];assert r["initial_owner"]==b["initial_owner"] and r["phases"][0]==b["phases"][0] and r["training_ticks"]==b["training_ticks"]==2160 and a["source_eval_ticks"]==648 and a["source_probe_kinds"]=={"actual_current_training_probe":108}
 return dict(status="EXACT_MATCHED_Y72_NATIVE_COHORT",seed=seed,initial_owner=b["initial_owner"],arms=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.root,a.seed)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print({k:v["receipts"]["metrics"]for k,v in d["arms"].items()})
if __name__=="__main__":main()
