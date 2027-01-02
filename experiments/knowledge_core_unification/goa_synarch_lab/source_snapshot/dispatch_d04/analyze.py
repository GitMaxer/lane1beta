import json,numpy as np
from pathlib import Path
src=json.load(open("result.json"));rs=src["rows"];out={"actual_held_calls":len(set((r["panel"],r["world"],r["cap"],r["method"],r["cap"]-r["feature_work"]-r["planner_work"])for r in rs)),"policy_results":len(rs),"accepted":sum(r["verified"]for r in rs),"caps":{},"paired_full":{}}
for panel in ("held","shift"):
 for cap in (16384,65536,262144,10000000):
  for p in set(r["policy"]for r in rs):
   rows=[r for r in rs if (r["panel"],r["cap"],r["policy"])==(panel,cap,p)];ok=[r for r in rows if r["verified"]]
   out["caps"][f"{panel}/{cap}/{p}"]=dict(accepted=len(ok),total=len(rows),total_work=sum(r["charged"]for r in rows),median_complete_work=float(np.median([r["charged"]for r in ok]))if ok else None,ood=sum(r["ood"]is True for r in rows))
 d={(r["world"],r["policy"]):r for r in rs if r["panel"]==panel and r["cap"]==10000000};ks=sorted(set(k for k,_ in d))
 for p in set(r["policy"]for r in rs):
  delta=[d[k,p]["charged"]-d[k,"internal_adaptive"]["charged"] for k in ks]
  out["paired_full"][f"{panel}/{p}"]=dict(work_delta=sum(delta),wins=sum(x<0 for x in delta),losses=sum(x>0 for x in delta),ties=sum(x==0 for x in delta),method_only_delta=sum(d[k,p]["work"]-d[k,"internal_adaptive"]["work"] for k in ks),median_wall_delta_us=float(np.median([d[k,p]["wall_ns"]+d[k,p]["planner_ns"]-d[k,"internal_adaptive"]["wall_ns"] for k in ks])/1000))
Path("analysis.json").write_text(json.dumps(out,indent=2,sort_keys=True))
