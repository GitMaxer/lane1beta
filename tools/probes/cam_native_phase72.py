"""Actual native same-clock support-sparse Mesh arithmetic parity."""
import argparse,json,time
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path
from tools.probes.cam_native_phase58 import normalize_runtime_snapshot,differing_paths
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from ziwago.research.cam_sparse_mesh import sparse_mesh_trial
from tools.probes.cam_native_phase66 import build_scaled
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def run(seed,scaled):
    c,old,*_=(build_scaled(seed) if scaled else _build_forks(seed));_,_,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        make,indices=curriculum(c,old,1 if scaled else 2,"cam_sparse_mesh_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init);arms={};states={}
        modes=("plain","observe","sparse");shift=seed%3;order=modes[shift:]+modes[:shift]
        for mode in order:
            scope=nullcontext([]) if mode=="plain" else sparse_mesh_trial(c,mode=mode,anchor_sha256=init,source_sha256=source,disposable=True)
            mesh=c.moe_cortex.synaptic_mesh;original=type(mesh).learn;wall=[]
            def timed(owner,*args,**kwargs):
                if owner is not mesh:return original(owner,*args,**kwargs)
                t0=time.perf_counter_ns()
                result=original(owner,*args,**kwargs)
                wall.append(time.perf_counter_ns()-t0);return result
            with scope as rows,patch.object(type(mesh),"learn",timed):
                t,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan)
            _same_exposure(pilot,t);post=_identity(c);states[mode]=c.export_runtime_state();assert data_sha256(states[mode])==post
            ev=evaluate(c,{"old":old,"fresh":fresh},("native",),max_seconds=600.);assert _identity(c)==post
            arms[mode]=dict(training=t,rows=rows,wall_learn_ns=wall,post_sha256=post,evaluation=ev)
            print(seed,scaled,mode,len(rows),sum(wall),flush=True)
            restore(origin,init)
        a,b=arms["observe"],arms["sparse"];plain=arms["plain"]
        changed=differing_paths(states["observe"],states["sparse"])
        plain_changed=differing_paths(states["plain"],states["sparse"])
        na,ap=normalize_runtime_snapshot(states["observe"]);nb,bp=normalize_runtime_snapshot(states["sparse"]);np_,pp=normalize_runtime_snapshot(states["plain"])
        assert ap==bp==pp and all(k in ap for k in changed+plain_changed) and na==nb==np_
        a.update(normalized_post_sha256=na);b.update(normalized_post_sha256=nb);plain.update(normalized_post_sha256=np_)
        for key in ("credit_receipts","physical_receipts","query_receipts"):assert a["training"][key]==b["training"][key]==plain["training"][key],key
        assert len(a["wall_learn_ns"])==len(b["wall_learn_ns"])==len(plain["wall_learn_ns"])
        assert [{k:v for k,v in x.items() if k!="elapsed_ns"} for x in a["rows"]]==[{k:v for k,v in x.items() if k!="elapsed_ns"} for x in b["rows"]]
        for k in ("results","physical_ticks"):assert a["evaluation"][k]==b["evaluation"][k]==plain["evaluation"][k],k
        qa=a["evaluation"]["settled"];qb=b["evaluation"]["settled"]
        quiet_changed=differing_paths(qa,qb)
        assert all(path==["protected_witness","observed_language_records"] for path in quiet_changed),quiet_changed
        assert qa["protected_owners_unchanged"] and qb["protected_owners_unchanged"]
        return dict(seed=seed,scaled=scaled,source_sha256=source,actual_native_training_pilot=pilot,arms=arms,initial_restored=True,normalization_paths=ap,actual_differing_paths=changed,plain_differing_paths=plain_changed,quiet_differing_paths=quiet_changed,order=order)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[571,577,587]);p.add_argument("--scaled",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s,a.scaled) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SUPPORT_SPARSE_MESH",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
