"""Actual native eager versus lazy exact eligibility reconstruction."""
import argparse,json
from pathlib import Path
from tools.probes.cam_native_phase58 import normalize_runtime_snapshot,differing_paths
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from ziwago.research.cam_eligibility_frames import eligibility_frame_trial
from ziwago.research.cam_lazy_eligibility import lazy_eligibility_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def run(seed):
    c,old,*_=_build_forks(seed);_,_,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,2,"cam_lazy_eligibility_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init);arms={};states={}
        for mode in ("eager","lazy"):
            with eligibility_frame_trial(c,mode="packed",anchor_sha256=init,source_sha256=source,disposable=True) as rows,lazy_eligibility_trial(c,mode=mode,disposable=True) as memory:
                t,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan)
            _same_exposure(pilot,t);post=_identity(c);states[mode]=c.export_runtime_state();assert data_sha256(states[mode])==post
            ev=evaluate(c,{"old":old,"fresh":fresh},("native",));assert _identity(c)==post
            arms[mode]=dict(training=t,rows=rows,memory=memory,post_sha256=post,evaluation=ev)
            print(seed,mode,len(rows),memory,flush=True)
            restore(origin,init)
        a,b=arms["eager"],arms["lazy"]
        changed=differing_paths(states["eager"],states["lazy"])
        na,ap=normalize_runtime_snapshot(states["eager"]);nb,bp=normalize_runtime_snapshot(states["lazy"])
        assert ap==bp and all(k in ap for k in changed) and na==nb
        a.update(normalized_post_sha256=na);b.update(normalized_post_sha256=nb)
        for key in ("credit_receipts","physical_receipts","query_receipts"):assert a["training"][key]==b["training"][key],key
        mutable={"consumed","decode_exact","lazy_authorized","sources_released"}
        assert [{k:v for k,v in x.items() if k not in mutable} for x in a["rows"]]==[{k:v for k,v in x.items() if k not in mutable} for x in b["rows"]]
        for k in ("results","physical_ticks"):assert a["evaluation"][k]==b["evaluation"][k],k
        qa=a["evaluation"]["settled"];qb=b["evaluation"]["settled"]
        quiet_changed=differing_paths(qa,qb)
        assert all(path==["protected_witness","observed_language_records"] for path in quiet_changed),quiet_changed
        assert qa["protected_owners_unchanged"] and qb["protected_owners_unchanged"]
        return dict(seed=seed,source_sha256=source,actual_native_training_pilot=pilot,arms=arms,initial_restored=True,normalization_paths=ap,actual_differing_paths=changed,quiet_differing_paths=quiet_changed)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[487,491,499]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_LAZY_ELIGIBILITY",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
