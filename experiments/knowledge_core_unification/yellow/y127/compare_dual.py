"""Actual independent three-arm matched baseline/anchor/physical certificate."""
import argparse,json
from pathlib import Path
def run(control,dual,seed):
 R={}
 for arm in ("split_frozen","split_refresh","split_dual"):
  root=dual if arm=="split_dual"else control
  a,b,c=(json.loads((root/f"{seed}-{arm}.{s}.json").read_text())for s in ("chain","receipts","archive"))
  assert a["status"]==("INDEPENDENT_Y127_DUAL_WITNESS_CHAIN_PASS"if arm=="split_dual"else"INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS")
  assert b["status"]==("INDEPENDENT_Y127_FULL_REHEARSAL_AUDIT_PASS"if arm=="split_dual"else"INDEPENDENT_Y117_FULL_REHEARSAL_AUDIT_PASS")
  assert c["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"]and a["seed"]==b["seed"]==seed and a["arm"]==b["arm"]==arm
  R[arm]=dict(chain=a,receipts=b,archive=c)
 f=R["split_frozen"];r=R["split_refresh"];d=R["split_dual"]
 for o in (r,d):
  for k in ("baseline_evidence_sha","full_w_sha","chosen","B","A_exact","training_ticks"):assert f["receipts"][k]==o["receipts"][k]
  for k in ("midpoint_weight_sha","midpoint_source_eval_ticks","midpoint_prior_features","midpoint_observed_features"):assert f["chain"][k]==o["chain"][k]
 assert d["chain"]["midpoint_active_features"]==d["chain"]["midpoint_observed_features"] and d["chain"]["both_positive"]==d["chain"]["both_retained"]
 return dict(status="EXACT_MATCHED_THREE_ARM_DUAL_WITNESS_COHORT",seed=seed,arms=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("control",type=Path);p.add_argument("dual",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.control,a.dual,a.seed)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print({k:v["receipts"]["final"]for k,v in d["arms"].items()})
if __name__=="__main__":main()
