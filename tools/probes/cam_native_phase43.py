"""Actual embedded DualHippocampus owner, native checkpoint and strict sensory admission."""
from __future__ import annotations
import argparse,hashlib,json,tempfile
from pathlib import Path
import numpy as np
import torch

from tools.probes.cam_native_phase21 import _build_forks
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial,sensory_read_trial
from ziwago.research.cam_sensory_manifest import sensory_owner_manifest,verify_sensory_owner_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def run(seed,load):
    core,*_=_build_forks(seed)
    # Native column registration only so a self-contained checkpoint is
    # structurally valid. No speech training/semantic claim.
    for t in core._id_to_token_raw:core.dendritic_plateau_readout._ensure_token_col(t)
    initial=core.export_runtime_state();init=data_sha256(initial);src=runtime_source_sha256()
    def restore(state,digest):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest:raise RuntimeError("Whole native owner restore differs")
    try:
        dual=core.life.hippo;h=dual.episodic
        width=dual.n_ec;x=np.random.default_rng(seed).normal(size=(load+8,width)).astype(np.float32)
        h_start=h.tick_n;d_start=dual.tick_n;chem=int(core.chemistry.tick)
        with sensory_write_trial(h,namespace=f"cam-sensory-checkpoint-{seed}-{load}",count=load,disposable=True) as writes:
            for v in x[:load]:
                dual.tick(torch.from_numpy(v),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
        assert h.tick_n-h_start==dual.tick_n-d_start==len(writes)==load and int(core.chemistry.tick)==chem
        manifest=sensory_owner_manifest(h,source_sha256=src,disposable=True);pin=data_sha256(manifest)
        state=core.export_runtime_state();anchor=data_sha256(state)
        q=x+.35*np.random.default_rng(seed+10000).normal(size=x.shape).astype(np.float32)
        def read(label):
            dual=core.life.hippo;h=dual.episodic
            start=dual.tick_n;hs=h.tick_n;clock=int(core.chemistry.tick)
            proof=verify_sensory_owner_manifest(h,manifest,expected_manifest_sha256=pin,disposable=True)
            outputs=[]
            with sensory_read_trial(h,SensoryPolicy("certified_raw",.75,.2,projection_fraction=.75),disposable=True,
                                     manifest=manifest,expected_manifest_sha256=pin) as recs:
                for v in q:outputs.append(dual.tick(torch.from_numpy(v),ach=.8,adenosine=0.,learn=False))
            assert dual.tick_n-start==h.tick_n-hs==len(q) and int(core.chemistry.tick)==clock
            assert verify_sensory_owner_manifest(h,manifest,expected_manifest_sha256=pin,disposable=True)==proof
            rows=[dict(**r,actual_ca3_sha256=data_sha256(out.hippo.ca3),actual_mismatch=float(out.hippo.mismatch),
                       actual_ca3_tick=hs+i+1,actual_dual_tick=start+i+1) for i,(r,out) in enumerate(zip(recs,outputs,strict=True))]
            assert all(r["output_sha256"]==r["actual_ca3_sha256"] for r in rows)
            return dict(proof=proof,rows=rows,dual_ticks=len(q),hippo_ticks=len(q),life_chemical_ticks=0)
        before=read("before");restore(state,anchor)
        with tempfile.TemporaryDirectory(prefix="cam_sensory_manifest_") as folder:
            f=Path(folder)/"native.pt";save=core.save_self_contained_checkpoint(f)
            restore(state,anchor)
            load_validation=core.load_self_contained_checkpoint(f)
            restored=core.export_runtime_state();restored_sha=data_sha256(restored)
            after=read("after")
            if before!=after:raise RuntimeError("Actual sensory owner checkpoint decisions differ")
            restore(restored,restored_sha)
            dual=core.life.hippo;h=dual.episodic
            neg=[]
            def reject(label,m,expected):
                before=_identity(core);clock=(dual.tick_n,h.tick_n,int(core.chemistry.tick))
                try:
                    with sensory_read_trial(h,SensoryPolicy("certified_raw",.75,.2),disposable=True,
                                         manifest=m,expected_manifest_sha256=expected):
                        raise RuntimeError("Invalid sensory manifest admitted")
                except ValueError as exc:neg.append(dict(label=label,reason=str(exc)))
                assert _identity(core)==before and clock==(dual.tick_n,h.tick_n,int(core.chemistry.tick))
            reject("wrong_manifest_pin",manifest,"0"*64)
            tampered={**manifest,"source_sha256":"0"*64}
            reject("wrong_source_pin",tampered,data_sha256(tampered))
            tampered={**manifest,"owner_sha256":"0"*64}
            reject("wrong_owner_pin",tampered,data_sha256(tampered))
            eid=next(iter(h.cam_sensory_anchors))
            h.cam_sensory_anchors[eid]["input"][0]+=1.
            reject("changed_raw_anchor",manifest,pin)
            restore(restored,restored_sha)
            dual=core.life.hippo;h=dual.episodic
            h.cam_sensory_anchors[eid]["address_id"]="0"*64
            reject("stale_address",manifest,pin)
            restore(restored,restored_sha)
            return dict(seed=seed,load=load,source_sha256=src,manifest=manifest,manifest_sha256=pin,writes=writes,
                        exact_actual_dual_writes=load,life_chemical_writes=0,checkpoint_bytes=f.stat().st_size,
                        checkpoint_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),native_save=save,native_load=load_validation,
                        before=before,after=after,negatives=neg,initial_restored=True)
    finally:restore(initial,init)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--loads",type=int,nargs="+",default=[16,32,64]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or not 1<=len(a.loads)<=3 or any(not 1<=x<=64 for x in a.loads):
        p.error("Unused output, bounded unique fixtures")
    rows=[run(s,n) for s in a.seeds for n in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_EMBEDDED_SENSORY_MANIFEST_CHECKPOINT_DIAGNOSTIC",fixtures=rows,
         G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
