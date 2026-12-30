"""Post-hoc exact measured same-dose sparse action inventory baseline.
Actual RFC27 archived calibration tapes only. Not a new native execution,
not a preregistered competitor or an independent replay of chosen actions.
No extrapolated response, no role identity/semantic promotion.
"""
from pathlib import Path
import json,hashlib,resource
import numpy as np
from transport import (DEV,HOLD,INTERIOR,SPARSE,DOSE,DETECT,ROLES,ThresholdTape,effect,metrics,rms,
                       need,MODES)
from experiment27 import SCHEMA,SCOPE

def diagnostic(path,verified):
 text=path.read_text();h=hashlib.sha256(text.encode()).hexdigest()
 need(h=="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd","exact official raw")
 prefix=json.dumps(dict(schema=SCHEMA,scope=SCOPE),separators=(",",":"))[:-1]+',"owners":['
 need(text.startswith(prefix),"schema");pos=len(prefix);dec=json.JSONDecoder();rows=[]
 for i,seed in enumerate(DEV+HOLD):
    x,pos=dec.raw_decode(text,pos);need(x["seed"]==seed,"owner")
    for s in INTERIOR:
        arms=x["arms"][s];z=ThresholdTape.decode(arms["off"])
        # SPARSE probes were obtained before references, not selected by goals.
        probes={k:ThresholdTape.decode(arms[k])for k in SPARSE}
        probes={k:t for k,t in probes.items()if abs(t.trace.cost-DOSE)<=1e-14}
        need(len(probes)==4,"fixed matched-dose probe inventory")
        goals={r:effect(z.trace,ThresholdTape.decode(arms["reference:"+r]).trace)for r in ROLES}
        pick={r:min(probes,key=lambda k:(rms(effect(z.trace,probes[k].trace)-goals[r]),k))for r in ROLES}
        for role,other in (ROLES,ROLES[::-1]):
            g=goals[role];n=rms(g);t=probes[pick[role]]
            own=metrics(z.trace,t.trace,g);wrong=metrics(z.trace,probes[pick[other]].trace,g)
            official=verified["rows"][i]["report"][s]["roles"][role]["modes"]
            rows.append(dict(seed=seed,state=s,role=role,selected_probe=pick[role],other_probe=pick[other],
                target_rms=n,physical_rel=own["relative"],absolute=rms(effect(z.trace,t.trace)-g),dose=own["cost"],
                wrong_relative=wrong["relative"],different_probe=pick[role]!=pick[other],
                measured_target_close=bool(n>=DETECT and own["relative"]<=.5),
                diagnostic_role_contrast=bool(n>=DETECT and own["relative"]<=.5 and wrong["relative"]-own["relative"]>=.15 and pick[role]!=pick[other]),
                protected=own["protected"],atp_deficit=own["atp_deficit"],
                original_rel={m:official[m]["physical"]["relative"]for m in MODES}))
    del x
    if i+1<len(DEV+HOLD):need(text[pos]==",","array separator");pos+=1
 need(text[pos:]==']}','terminal')
 summary={}
 for split,seeds in (("dev",DEV),("hold",HOLD)):
    rr=[r for r in rows if r["seed"]in seeds]
    denom=np.linalg.norm([r["target_rms"]for r in rr])
    weighted=lambda vals:float(np.linalg.norm(vals)/denom)
    summary[split]=dict(n=len(rr),measured_inventory_weighted=weighted([r["absolute"]for r in rr]),
       measured_inventory_mean_relative=float(np.mean([r["physical_rel"]for r in rr])),
       within_half=sum(r["measured_target_close"]for r in rr),role_contrast_only=sum(r["diagnostic_role_contrast"]for r in rr),
       distinct_probe_roles=sum(r["different_probe"]for r in rr),
       original_weighted={m:weighted([r["target_rms"]*r["original_rel"][m]for r in rr])for m in MODES},
       wins_vs_original={m:sum(r["physical_rel"]<r["original_rel"][m]for r in rr)for m in MODES})
 return dict(scope="posthoc measured calibration library; no independent action repeat, no semantic qualification or new native runs",raw_sha=h,summary=summary,rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":
 p=Path(__import__("sys").argv[1])
 print(json.dumps(diagnostic(p/"rfc27-native.json",json.loads((p/"rfc27-native-verified.json").read_text())),sort_keys=True))
