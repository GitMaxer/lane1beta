"""Cross-arm exact matched split cohort; no inference authority."""
import argparse,json
from pathlib import Path
def run(root,seed):
 R={}
 for arm in ("split_frozen","split_refresh"):
  a=json.load(open(root/f"{seed}-{arm}.chain.json"));b=json.load(open(root/f"{seed}-{arm}.receipts.json"));c=json.load(open(root/f"{seed}-{arm}.archive.json"))
  assert a["status"]=="INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS"and b["status"]=="INDEPENDENT_Y117_FULL_REHEARSAL_AUDIT_PASS"and c["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"
  assert a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"] and a["seed"]==b["seed"]==seed and a["arm"]==b["arm"]==arm
  R[arm]=dict(chain=a,receipts=b,archive=c)
 f=R["split_frozen"];r=R["split_refresh"]
 for k in ("baseline_evidence_sha","full_w_sha","chosen","B","A_exact","training_ticks"):
  assert f["receipts"][k]==r["receipts"][k]
 for k in ("midpoint_weight_sha","midpoint_source_eval_ticks","midpoint_prior_features","midpoint_observed_features"):
  assert f["chain"][k]==r["chain"][k]
 assert f["chain"]["midpoint_active_features"]==f["chain"]["midpoint_prior_features"] and r["chain"]["midpoint_active_features"]==r["chain"]["midpoint_observed_features"]
 return dict(status="EXACT_MATCHED_SPLIT_REFRESH_COHORT",seed=seed,arms=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.root,a.seed)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print({k:v["receipts"]["final"]for k,v in d["arms"].items()})
if __name__=="__main__":main()
