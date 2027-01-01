"""Held source contexts only after reading an intact locked policy."""
import json,hashlib,collections,math
from pathlib import Path
from evaluate import collect
from uncertainty import Policy
from calibrate import arrays,evaluate_policy
from experiments.knowledge_core_unification.hkb.contract import encode
for line in Path("LOCK_CODE.sha256").read_text().splitlines():
 expected,path=line.split()
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
p=json.load(open("policy.json"));locked=p["locked"]
assert hashlib.sha256(encode(locked)).hexdigest()==p["sha256"]
assert not set(locked["train_seeds"]+locked["calibration_seeds"])&{55201,55207,55211}
sensitivity=json.load(open("sensitivity_policy.json"))
assert hashlib.sha256(encode(sensitivity["locked"])).hexdigest()==sensitivity["sha256"]
assert sensitivity["locked"]["base_policy_sha"]==p["sha256"]
for filename,digest in sensitivity["locked"]["data_sha"].items():assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest
held=collect("held")
open("held.json","w").write(json.dumps(held))
rows=held["rows"]
def baseline(rs):
 a=[r for r in rs if r["baseline"]=="candidate_only"]
 correct=sum(r["truth"] is not None and tuple(r["truth"])==tuple(r["baseline_candidate"]) for r in a)
 return dict(accepted=len(a),correct=correct,wrong=len(a)-correct,risk=(len(a)-correct)/len(a) if a else 0.)
def report(rs):
 out={"baseline":baseline(rs)}
 for label,c in locked["policies"].items():out[label]=evaluate_policy(arrays(rs,c["method"]),Policy(**(c["policy"]|{"enabled":c["eligible_policies"]>0})))
 for k,x in out.items():
  n=x["accepted"];r=x["risk"];z=1.96
  x["wilson95_upper"]=(r+z*z/(2*n)+z*math.sqrt(r*(1-r)/n+z*z/(4*n*n)))/(1+z*z/n) if n else 1.
 return out
summary={"policy_sha":p["sha256"],"total":len(rows),"positive":sum(r["truth"] is not None for r in rows),"overall":report(rows),
         "by_mode":{m:report([r for r in rows if r["mode"]==m]) for m in sorted(set(r["mode"] for r in rows))},
         "by_width":{str(w):report([r for r in rows if r["width"]==w]) for w in (256,512)},
         "by_seed":{str(s):report([r for r in rows if r["seed"]==s]) for s in (55201,55207,55211)},
         "sensitivity_sha":sensitivity["sha256"],"sensitivity":{risk:{label:evaluate_policy(arrays(rows,c["method"]),Policy(**(c["policy"]|{"enabled":c["eligible_policies"]>0}))) for label,c in models.items()} for risk,models in sensitivity["locked"]["curves"].items()}}
open("summary.json","w").write(json.dumps(summary,indent=2,sort_keys=True))
print(summary)
