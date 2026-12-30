"""Replayed P39/P37, exact native source state plus pre-Mesh scalar counts."""
import argparse,importlib.util,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p39qual",ROOT/"purple_context_v39/qualification.py");p39=importlib.util.module_from_spec(spec);spec.loader.exec_module(p39)
require=p39.require
EXTRA=("zone_spike_cells","zone_positive_spikes","zone_weighted_positive_spikes","zone_frames_with_spikes","zone_frames_with_weighted_spikes","gate_zones","positive_gates","active_zone_count","gate_sum")
def check_extra(s):
    require(0<=s["zone_weighted_positive_spikes"]<=s["zone_positive_spikes"]<=s["zone_spike_cells"],"positive zone-spike inventory")
    require(0<=s["zone_frames_with_weighted_spikes"]<=s["zone_frames_with_spikes"]<=s["frames"],"actual positive spike frames")
    require(0<=s["positive_gates"]<=s["gate_zones"]and 0<=s["active_zone_count"]<=s["gate_zones"]and math.isfinite(s["gate_sum"])and s["gate_sum"]>=0,"actual finite route gates")
def premesh(ws):
    if not ws:return {"windows":0}
    o=dict(windows=len(ws),ticks=sum(w["clock"]for w in ws))
    for w in ws:
        p39.check_window(w);check_extra(w["summary"])
    for k in EXTRA:o[k]=sum(w["summary"][k]for w in ws)
    o["windows_with_spikes"]=sum(w["summary"]["zone_positive_spikes"]>0 for w in ws)
    o["windows_with_weighted_spikes"]=sum(w["summary"]["zone_weighted_positive_spikes"]>0 for w in ws)
    return o
def summarize(q):
    first=[];cont=[];other=[]
    for item in q:
        for i,g in enumerate(item["windows"]):
            if i==0:first.append(g[0]);cont.extend(g[1:])
            else:other.extend(g)
    return dict(first=premesh(first),first_continuation=premesh(cont),other_positions=premesh(other))
def strip_extra(rows):
    return [dict(key=r["key"],windows=[[dict(w,summary={k:v for k,v in w["summary"].items()if k not in EXTRA})for w in g]for g in r["windows"]])for r in rows]
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text())
    require(d["variant"]=="observed_A144_premesh"and p["variant"]=="observed_A144_physiology"and d["seed"]==p["seed"]==2963 and d["credit"]==p["credit"]=="dose"and d["pristine"]==p["pristine"]and d["release"]is False,"same actual fixed owner")
    a=p39.wave_records(f);b=p39.wave_records(prior)
    require(len(a)==len(b)==6 and all(p39.signature(x)==p39.signature(y)for x,y in zip(a,b)),"exact six-wave actual chronology")
    for k in ("initial","initial_stock","A6","negative","recover"):
        require(p39.panel_sig(d["panels"][k])==p39.panel_sig(p["panels"][k]),"exact actual prior panel "+k)
    for k in ("A6","cap1"):
        require(strip_extra(d["physiology"][k])==p["physiology"][k],"exact earlier scalar physiology")
    ps=d["physiology"];stock=p39.analyze_panel(d["panels"]["A6"],ps["A6"],0);recovery=p39.analyze_panel(d["panels"]["recover"],ps["cap1"],1)
    return dict(status="EXPOSED_A144_PREMESH_LOCALIZATION",release=False,same_prior_wave_and_physiology_receipts=True,physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q in d["panels"].values()for z in q),native_free_calls=sum(len(q)for q in d["panels"].values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:p39.aggregate(d["panels"][k])for k in ("A6","recover")},physiology={"stock":stock,"recovery":recovery},premesh={"stock":summarize(ps["A6"]),"recovery":summarize(ps["cap1"])})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--candidate",type=Path,required=True);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();o=verify(a.candidate,a.prior)
    a.out.write_text(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n");print(json.dumps(o["premesh"],indent=2))
