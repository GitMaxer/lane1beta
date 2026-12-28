"""Actual lossless physical Mesh eligibility carrier during native dwell."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from ziwago.research.cam_eligibility_frames import eligibility_frame_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def normalize_runtime_snapshot(state):
    """Only wall-clock record times and cache process identity/version."""
    import datetime
    core=state["core"];paths=[]
    for i,rec in enumerate(core.get("language_memory_records",[])):
        stamp=rec["observed_at"]
        if not isinstance(stamp,str) or datetime.datetime.fromisoformat(stamp).tzinfo is None:
            raise RuntimeError("Unexpected wall-clock observation stamp")
        rec["observed_at"]="wall-observation-time"
        paths.append(["core","language_memory_records",i,"observed_at"])
    cache=core.get("_apical_episode_cache")
    if cache is not None:
        for i,entry in enumerate(cache["memory_stamp"]["items"]):
            fields=entry["items"]
            if len(fields)==2 and fields[1] is None:continue
            if len(fields)!=6 or not isinstance(fields[0],str) or not all(type(fields[k]) is int for k in (1,2,5)):
                raise RuntimeError("Unexpected process-local apical cache stamp")
            for k in (1,2,5):
                fields[k]=0
                paths.append(["core","_apical_episode_cache","memory_stamp","items",i,"items",k])
    return data_sha256(state),paths

def differing_paths(a,b,path=()):
    if data_sha256(a)==data_sha256(b):return []
    if type(a) is dict and type(b) is dict and a.keys()==b.keys():
        return [v for k in sorted(a,key=str) for v in differing_paths(a[k],b[k],path+(k,))]
    if type(a) in (list,tuple) and type(b)==type(a) and len(a)==len(b):
        return [v for i,(x,y) in enumerate(zip(a,b)) for v in differing_paths(x,y,path+(i,))]
    return [list(path)]

def run(seed):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        # Same native training plan and actual physical tick IDs.
        make,indices=curriculum(c,old,2,"cam_eligibility_carrier_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init);arms={};states={}
        for mode in ("observe","packed"):
            with eligibility_frame_trial(c,mode=mode,anchor_sha256=init,source_sha256=source,disposable=True) as rows:
                t,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan)
            _same_exposure(pilot,t);post=_identity(c);states[mode]=c.export_runtime_state();assert data_sha256(states[mode])==post
            ev=evaluate(c,{"old":old,"fresh":fresh},("native",));assert _identity(c)==post
            arms[mode]=dict(training=t,rows=rows,post_sha256=post,evaluation=ev)
            print(seed,mode,len(rows),sum(x["consumed"] for x in rows),sum(x["sources_released"] is True for x in rows),
                sum(x["zonal_bytes"]+x["recurrent_bytes"] for x in rows),sum(x["carrier_bytes"] for x in rows),flush=True)
            restore(origin,init)
        a,b=arms["observe"],arms["packed"]
        changed=differing_paths(states["observe"],states["packed"])
        na,ap=normalize_runtime_snapshot(states["observe"]);nb,bp=normalize_runtime_snapshot(states["packed"])
        assert ap==bp and all(k in ap for k in changed) and na==nb
        a.update(normalized_post_sha256=na);b.update(normalized_post_sha256=nb)
        assert a["training"]["credit_receipts"]==b["training"]["credit_receipts"]
        assert a["training"]["physical_receipts"]==b["training"]["physical_receipts"]
        assert a["training"]["query_receipts"]==b["training"]["query_receipts"]
        print("normalized exact",seed,len(changed),len(ap),na,flush=True)
        assert [{k:v for k,v in x.items() if k not in ("mode","sources_released")} for x in a["rows"]]==[{k:v for k,v in x.items() if k not in ("mode","sources_released")} for x in b["rows"]]
        for k in ("results","physical_ticks"):
            assert a["evaluation"][k]==b["evaluation"][k],k
        # The protected_witness includes the exact original observed_at
        # record hash. Each separate run retains that own witness before
        # and after evaluation; compare all other actual quiet evidence.
        qa=a["evaluation"]["settled"];qb=b["evaluation"]["settled"]
        quiet_changed=differing_paths(qa,qb)
        assert all(path==["protected_witness","observed_language_records"] for path in quiet_changed),quiet_changed
        assert qa["protected_owners_unchanged"] and qb["protected_owners_unchanged"]
        return dict(seed=seed,source_sha256=source,actual_native_training_pilot=pilot,arms=arms,initial_restored=True,normalization_paths=ap,actual_differing_paths=changed,quiet_differing_paths=quiet_changed)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[317,331,337]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_LOSSLESS_PHYSICAL_ELIGIBILITY_CARRIER",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
