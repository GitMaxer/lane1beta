"""Policy thresholds chosen only on train/cal; no held file read."""
import itertools,json,hashlib
import numpy as np
from evaluate import collect
from dataclasses import asdict
from uncertainty import Policy
from experiments.knowledge_core_unification.hkb.contract import encode
TARGET_RISK=.02
MIN_CAL_ACCEPTED=32

def arrays(rows,method):
 fs=[r["features"][method] for r in rows]
 good=np.array([f["best"] is not None and r["truth"] is not None and tuple(f["best"])==tuple(r["truth"]) for r,f in zip(rows,fs)])
 def col(k):return np.array([f[k] if f[k] is not None else -1. for f in fs])
 return (good,np.array([f["status"]=="scored" for f in fs]),col("score"),col("margin"),col("entropy"),col("mixture_gain"),col("coverage"))
def evaluate_policy(a,p):
 good,valid,s,m,e,g,c=a
 accept=p.enabled&valid&(s<=p.max_score)&(m>=p.min_margin)&(e<=p.max_entropy)&(g<=p.max_mix_gain)&(c>=p.min_coverage)
 count=int(accept.sum());right=int((accept&good).sum());wrong=count-right
 return dict(accepted=count,correct=right,wrong=wrong,risk=wrong/count if count else 0.)
def fit(train,cal,method,residual):
 a,b=arrays(train,method),arrays(cal,method);best=None;admitted=0
 grid=itertools.product((.003,.008,.015,.025,.04,.06,.09,.13,.2,.3,.4,.6),
                        (.001,.003,.006,.01,.02,.04,.08),
                        (.25,.45,.65,.85,1.) if residual else (1.,),
                        (.002,.006,.015,.03,1.) if residual else (1.,),
                        (.5,.75))
 for args in grid:
    p=Policy(*args);tr=evaluate_policy(a,p)
    if tr["accepted"]<MIN_CAL_ACCEPTED or tr["risk"]>TARGET_RISK:continue
    cv=evaluate_policy(b,p)
    if cv["accepted"]<MIN_CAL_ACCEPTED or cv["risk"]>TARGET_RISK:continue
    admitted+=1
    # Maximize verified correct calibration coverage, then train coverage,
    # then prefer simpler/conservative policy. Never consult held labels.
    rank=(cv["correct"],-cv["wrong"],tr["correct"],-tr["wrong"],-p.max_score,p.min_margin,-p.max_entropy,-p.max_mix_gain,p.min_coverage)
    if best is None or rank>best[0]:best=(rank,p,tr,cv)
 if best is None:
    p=Policy(0.,1.,0.,0.,1.,False);tr=evaluate_policy(a,p);cv=evaluate_policy(b,p)
 else:_,p,tr,cv=best
 return dict(method=method,policy=asdict(p),train=tr,cal=cv,eligible_policies=admitted)
if __name__=="__main__":
 train=collect("train");open("train.json","w").write(json.dumps(train))
 cal=collect("cal");open("cal.json","w").write(json.dumps(cal))
 locked={"target_risk":TARGET_RISK,"min_cal_accepted":MIN_CAL_ACCEPTED,"train_seeds":[55001,55003,55007],"calibration_seeds":[55101,55103,55109],"policies":{label:fit(train["rows"],cal["rows"],method,residual) for label,method,residual in (
     ("scalar_calibrated","scalar",False),("scalar_residual","scalar",True),("robust","robust",True),("recurrent","recurrent",True))}}
 digest=hashlib.sha256(encode(locked)).hexdigest()
 open("policy.json","w").write(json.dumps({"sha256":digest,"locked":locked},indent=2,sort_keys=True))
 print("LOCKED",digest,locked,flush=True)
