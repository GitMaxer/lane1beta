"""Aggregate exact matched physical trajectories and actual held expression."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
ARMS=("default_observe","recovery_observe","recovery_guarded","recovery_revoked")
def arr(d):
    x=base64.b64decode(d["b64"],validate=True);assert hashlib.sha256(x).hexdigest()==d["sha256"]
    return np.frombuffer(x,dtype=np.dtype(d["dtype"])).reshape(d["shape"])
def load(path):
    records=[json.loads(l)for l in path.open()];t=records[-1];assert t["status"]=="COMPLETE"
    poses=np.concatenate([arr(r["values"])for r in records if r["stage"]=="physical_receipt"])
    p={(r["tag"],r["key"]):r for r in records if r["stage"]=="panel"}
    cb=[r for r in records if r["stage"]=="actual_swr_callback"]
    repin=[r for r in records if r["stage"]=="trusted_evaluation_repin"]
    return t,poses,p,cb,repin
def main():
    p=argparse.ArgumentParser();p.add_argument("first",type=Path);p.add_argument("second",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    native={}
    for i,base in enumerate((a.first,a.second),1):
        for arm in ARMS:native[i,arm]=load(base/f"3461-{arm}.jsonl")
    out={}
    for i in (1,2):
        data={}
        for arm in ARMS:
            t,ph,pan,cb,re=native[i,arm]
            data[arm]=dict(phase_ticks=t["phase_ticks"],transitions=t["phase_transitions"],pre_exact=t["pre_exact"],post_exact=t["post_exact"],retained=t["retained"],apical_updates=t["apical_updates"],callback_sources=[r["source"]for r in cb],callback_statuses=[r["status"]for r in cb],actual_native_registrations=sum(len(r["registrations"])for r in cb),apical_weight_changes=sum(r["w_before"]!=r["w_after"]for r in cb),trace_changes=sum(r["trace_before"]!=r["trace_after"]for r in cb),first_wake_after_nrem=next((x["tick"]for x in t["phase_transitions"]if x["old"]=="rem"and x["new"]=="awake"),None),trusted_repin=re,final_mean_atp=float(ph[-1,5]),actual_nrem_overlap=t["actual_nrem_mean_zone_overlap"])
        # Exact pre-NREM physical parity; no same-rate differences before intervention.
        default=native[i,"default_observe"][1];pre=np.where(default[:,1]==1)[0][0]
        all_pre={arm:bool(np.array_equal(default[:pre],native[i,arm][1][:pre]))for arm in ARMS}
        rec=native[i,"recovery_observe"][1];rec_parity={arm:bool(np.array_equal(rec,native[i,arm][1]))for arm in ARMS[1:]}
        obs=native[i,"recovery_observe"][2];guard=native[i,"recovery_guarded"][2];rev=native[i,"recovery_revoked"][2]
        same_pre=all(all(obs[k][f]==guard[k][f]==rev[k][f]for f in ("actual","ranks","events","receipts","scoped","sidecar_after"))for k in obs if k[0]=="pre")
        diff=[]
        for k,r in obs.items():
            if k[0]!="post"or k not in guard:continue
            g=guard[k];v=rev[k]
            diff.append(dict(key=k[1],observer_exact=r["exact"],guarded_exact=g["exact"],revoked_exact=v["exact"],observer_rank=r["ranks"][0]["rank"],guarded_rank=g["ranks"][0]["rank"],revoked_rank=v["ranks"][0]["rank"],observer_eventful=r["ranks"][0]["eventful"],guarded_eventful=g["ranks"][0]["eventful"],revoked_eventful=v["ranks"][0]["eventful"],exact_score_match=r["ranks"][0]["score_f32_sha256"]==g["ranks"][0]["score_f32_sha256"]))
        out[f"run{i}"]=dict(arms=data,pre_nrem_ticks=int(pre),pre_nrem_physical_exact=all_pre,recovery_physical_exact=rec_parity,pre_held_receipts_exact=same_pre,post_held_differences=diff)
    out["execution_permitted"]=False;out["unique_seeds"]=1
    with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps({i:{k:v for k,v in x.items()if k!="post_held_differences"}for i,x in out.items()if i.startswith("run")},indent=2))
if __name__=="__main__":main()
