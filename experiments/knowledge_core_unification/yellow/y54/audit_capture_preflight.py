"""Preserve original native baseline capture-plumbing exit, no final semantics."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
def read(p):
 H=hashlib.sha256();c=Counter();anchors=[];panels={};risk=None;proposal=None;t=None;start=None
 for l in p.open("rb"):
  H.update(l);r=json.loads(l);st=r["stage"];c[st]+=1
  if st=="start":start=r
  elif st=="wave_anchor":anchors.append({k:r[k]for k in ("wave","bank","sidecar","fact_counts","projector_sha","clock")})
  elif st=="panel":panels[r["key"]]=[r["actual"],r["ranks"],r["events"],r["receipts"],r["sidecar_after"]]
  elif st=="risk_snapshot":risk=r
  elif st=="benefit_snapshot":proposal=r
  elif st=="terminal":t=r
 assert start["seed"]==t["seed"]==3803 and t["status"]=="FAIL"and t["error"]=="unexpected capture tensor"
 assert c["relation_ca3_write"]==108 and c["native_pair_credit"]==108 and len(anchors)==6 and anchors[-1]["clock"]==1080 and risk["source_count"]==36 and c["full_projector_chunk"]==0 and c["selection"]==0 and len(panels)==18
 return dict(arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),raw_bytes=p.stat().st_size,actual_source_writes=108,actual_train_ticks=1080,full_projector_sha=risk["projector_sha"],actual_A_panels=18,actual_candidate_sources=36,initial_owner=start["owner"],execution_permitted=False),anchors,panels,risk,proposal
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs=2,type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 x=read(a.raw[0]);y=read(a.raw[1]);assert x[0]["initial_owner"]==y[0]["initial_owner"] and x[1:]==y[1:]
 o=dict(status="EXACT_MATCHED_BASELINE_CAPTURE_FAILURE_NO_FINAL_OUTCOME",arms=[x[0],y[0]],exact_A_panels=18,exact_wave_receipts=6,source_risk_and_shortlist_proposal_exact=True,execution_permitted=False)
 with a.out.open("x")as f:json.dump(o,f,indent=2,sort_keys=True);f.write("\n")
 print(o)
if __name__=="__main__":main()
