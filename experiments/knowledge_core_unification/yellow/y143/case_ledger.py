"""Case-level paired comparison from independently qualified native Y143 receipt."""
import argparse,json
from pathlib import Path
def run(proof):
 assert proof["status"]=="INDEPENDENT_Y143_NATIVE_INVERSE_PASS"and proof["execution_permitted"]is False
 modes=("rehearsal","source_calibrated","wrong_source","opposite","stock_repeat")
 p={(r["mode"],r["key"]):r for r in proof["records"]};keys=sorted(k for mode,k in p if mode=="rehearsal")
 assert len(keys)==36 and len(p)==len(proof["records"])==180 and set(p)=={(m,k)for m in modes for k in keys}
 out={}
 for metric in ("first","exact","EOS"):
  base={k for k in keys if p["rehearsal",k][metric]};sets={m:{k for k in keys if p[m,k][metric]}for m in modes}
  assert sets["stock_repeat"]==base
  gains={m:sets[m]-base for m in modes};loss={m:base-sets[m]for m in modes}
  out[metric]=dict(stock=len(base),counts={m:len(s)for m,s in sets.items()},gains={m:sorted(s)for m,s in gains.items()},losses={m:sorted(s)for m,s in loss.items()},unique_same_row_vs_wrong=sorted(gains["source_calibrated"]-gains["wrong_source"]),unique_wrong_vs_same_row=sorted(gains["wrong_source"]-gains["source_calibrated"]),shared_gain=sorted(gains["wrong_source"]&gains["source_calibrated"]))
 return dict(status="EXACT_Y143_CASE_LEVEL_NATIVE_COMPARISON",seed=proof["seed"],raw_sha256=proof["raw_sha256"],comparison=out,first_recovered_not_exact={m:sorted(set(out["first"]["gains"][m])-set(k for k in keys if p[m,k]["exact"]))for m in modes},execution_permitted=False)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(json.loads(a.proof.read_text()))
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d["seed"],d["comparison"])
