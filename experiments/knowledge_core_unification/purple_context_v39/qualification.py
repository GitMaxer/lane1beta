"""Audit exactly repeated native P37 and report scalar physiology."""
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
from variant_audit import signature,wave_records
from audit import aggregate,initial_signature
def require(v,m):
    if not v:raise ValueError(m)
def panel_sig(q):
    return [(z["key"],z["clock"],z["exact"],z["actual"]["decision_ids"],z["ranks"],z["scoped"])for z in q]
def check_window(w):
    x=w["summary"];require(w["clock"]==x["frames"]>0,"actual frame clock")
    for s in (w["before"],w["after"]):
        n=s["cells"];require(n>0 and all(0<=s[k]<=n for k in ("down","refractory","atp_eligible","metabolic_gate_cells"))and math.isfinite(s["atp_sum"]),"bounded somatic state")
    require(0<=x["final_zonal"]<=x["observed_mesh_cells"]and 0<=x["zonal_proposals"]<=x["observed_mesh_cells"]and 0<=x["mesh_active"]<=x["observed_mesh_cells"]and 0<=x["zonal_event_frames"]<=x["frames"]and 0<=x["positive_cortical_summary_cells"]<=x["cortical_summary_cells"],"actual mesh/source inventory")
def describe(ws):
    if not ws:return {"windows":0}
    for w in ws:check_window(w)
    o={"windows":len(ws),"ticks":sum(w["clock"]for w in ws),"eventful_windows":sum(w["summary"]["zonal_event_frames"]>0 for w in ws)}
    for side in ("before","after"):
        cells=sum(w[side]["cells"]for w in ws)
        o[side]={"cells_observed":cells,**{k:sum(w[side][k]for w in ws)/cells for k in ("down","refractory","atp_eligible","metabolic_gate_cells","atp_sum")}}
    for k in ("observed_mesh_cells","zonal_proposals","final_zonal","mesh_active","zonal_event_frames","positive_cortical_summary_cells","cortical_summary_cells"):
        o[{"positive_cortical_summary_cells":"positive_combined_mesh_summary_cells","cortical_summary_cells":"combined_mesh_summary_cells"}.get(k,k)]=sum(w["summary"][k]for w in ws)
    return o
def analyze_panel(q,obs,recovery):
    require(len(q)==len(obs)==16,"full native held panel")
    first=[];follow=[];other=[];group_match=0
    for z,o in zip(q,obs):
        require(z["key"]==o["key"]and o["windows"],"same held call")
        groups=o["windows"]
        require(len(groups)==len(z["ranks"]),"observed actual decoder groups")
        for i,(g,r)in enumerate(zip(groups,z["ranks"])):
            require(g and all(1<=len(g)<=1+recovery for _ in g),"bounded native windows")
            require(g[0]["onset"]and all(not w["onset"]for w in g[1:]),"one native token onset, continuation not new onset")
            require(bool(r["eventful"])==any(w["summary"]["zonal_event_frames"]>0 for w in g),"actual final zonal event agrees with observed native read")
            group_match+=1
            if i==0:first.append(g[0]);follow.extend(g[1:])
            else:other.extend(g)
        require(sum(w["clock"]for g in groups for w in g)<=z["clock"],"decoder ticks within whole call")
    return dict(first=describe(first),first_continuation=describe(follow),other_positions=describe(other),matched_native_groups=group_match)
def verify(f,prior):
    d=json.loads(f.read_text());p=json.loads(prior.read_text())
    require(d["variant"]=="observed_A144_physiology"and d["seed"]==p["seed"]==2963 and d["credit"]==p["credit"]=="dose"and d["release"]is False and d["pristine"]==p["pristine"]and initial_signature(d)==initial_signature(p),"same actual prior seed and pristine")
    a=wave_records(f);b=wave_records(prior)
    require(len(a)==len(b)==6 and all(signature(x)==signature(y)for x,y in zip(a,b)),"exact six native exposure receipts")
    for k in ("initial","initial_stock","A6","negative","recover"):
        require(panel_sig(d["panels"][k])==panel_sig(p["panels"][k]),"exact actual prior panel "+k)
    stock=d["physiology"]["A6"];recovered=d["physiology"]["cap1"]
    s=analyze_panel(d["panels"]["A6"],stock,0);r=analyze_panel(d["panels"]["recover"],recovered,1)
    first_match=sum(x["windows"][0][0]==y["windows"][0][0]for x,y in zip(stock,recovered))
    return dict(status="EXPOSED_A144_NATIVE_PHYSIOLOGY_LOCALIZATION",release=False,same_six_wave_receipts=True,matched_first_window_scalar_receipts=first_match,physical_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"])+sum(z["clock"]for q in d["panels"].values()for z in q),native_free_calls=sum(len(q)for q in d["panels"].values()),sll_updates=sum(w["actual"]["scored"]for w in d["waves"]),panels={k:aggregate(d["panels"][k])for k in ("A6","recover")},physiology={"stock":s,"recovery":r})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--candidate",type=Path,required=True);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();o=verify(a.candidate,a.prior)
    a.out.write_text(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n");print(json.dumps(o["physiology"],indent=2));print(o["matched_first_window_scalar_receipts"])
