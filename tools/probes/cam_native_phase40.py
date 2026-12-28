"""Actual native event block packing, native checkpoint and exact local replay."""
from __future__ import annotations
import argparse,hashlib,json,tempfile,time
from pathlib import Path
import torch

from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase9 import (_build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate)
from tools.probes.cam_native_phase36 import mistake_wave
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_projector_replay import ReplayPolicy,apply_projector_replay
from ziwago.research.cam_replay_codec import pack_native_replay_bank,decode_event_bank
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def run(seed):
    core,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory()
    source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
    def restore(state,digest):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest:raise RuntimeError("Exact native block restore failed")
    def normalized(bank_sha):
        state=core.export_runtime_state()
        state["core"].pop("loaded_checkpoint_path",None)
        bank=state["spiking_language_loop"]["cam_event_replay_bank"]
        if type(bank) is dict:
            state["spiking_language_loop"]["cam_event_replay_bank"]=decode_event_bank(bank,expected_sha256=bank_sha)
        return data_sha256(state)
    try:
        make,indices=curriculum(core,old,2,"cam_phase6_train_synthetic")
        pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(initial,init)
        pre=capture_wave(core,make,indices,init,source,plan);_same_exposure(pilot,pre)
        old_state=core.export_runtime_state();old_sha=data_sha256(old_state)
        loop=core.spiking_language_loop
        bank_sha=data_sha256(loop.cam_event_replay_bank)
        raw=[dict(**{k:v for k,v in x.items() if k!="feature"},feature=x["feature"].tolist()) for x in loop.cam_event_replay_bank]
        make,indices=curriculum(core,wave,2,"cam_phase40_counterbalanced_train_repeated")
        pilot,plan=_wave(core,make,indices,2,old_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(old_state,old_sha)
        new=mistake_wave(core,make,indices,2,old_sha,source,plan,MistakePolicy("observe"))
        _same_exposure(pilot,new)
        assert data_sha256(loop.cam_event_replay_bank)==bank_sha
        dense_state=core.export_runtime_state();dense_sha=data_sha256(dense_state);dense_logical=normalized(bank_sha)
        groups={"old":old,"new_train_probe":new_probe,"fresh":fresh}
        with tempfile.TemporaryDirectory(prefix="cam_replay_block_") as folder:
            dense=Path(folder)/"dense.pt";packed=Path(folder)/"packed.pt"
            t=time.perf_counter();dense_v=core.save_self_contained_checkpoint(dense);dense_save=time.perf_counter()-t
            restore(dense_state,dense_sha)
            t=time.perf_counter();pack=pack_native_replay_bank(core,expected_sha256=bank_sha,anchor_sha256=dense_sha,source_sha256=source,disposable=True);pack_seconds=time.perf_counter()-t
            if normalized(bank_sha)!=dense_logical:raise RuntimeError("Packed actual native owner differs logically")
            packed_state=core.export_runtime_state();packed_sha=data_sha256(packed_state)
            encoded=loop.cam_event_replay_bank
            frame=encoded["frame"]
            corrupt={**encoded,"frame":frame[:-1]+bytes([frame[-1]^1])}
            for data,pin in [(corrupt,bank_sha),(encoded,"0"*64)]:
                try:decode_event_bank(data,expected_sha256=pin)
                except (ValueError,RuntimeError):pass
                else:raise RuntimeError("Corruption/native bank pin admitted")
            t=time.perf_counter();packed_v=core.save_self_contained_checkpoint(packed);packed_save=time.perf_counter()-t
            arms={}
            for name,path,state,digest in [("dense",dense,dense_state,dense_sha),("packed",packed,packed_state,packed_sha)]:
                restore(state,digest)
                t=time.perf_counter();validation=core.load_self_contained_checkpoint(path);load_seconds=time.perf_counter()-t
                if normalized(bank_sha)!=dense_logical:raise RuntimeError("Native checkpoint roundtrip differs")
                anchor=_identity(core)
                replay=apply_projector_replay(core,policy=ReplayPolicy("error",budget=16,seed=seed),
                    expected_bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
                evaluated=evaluate(core,groups,("native",))
                arms[name]=dict(validation=validation,load_seconds=load_seconds,replay=replay,
                                evaluated=evaluated,normalized_after=normalized(bank_sha))
            if arms["dense"]["replay"]!=arms["packed"]["replay"] or arms["dense"]["normalized_after"]!=arms["packed"]["normalized_after"]:
                raise RuntimeError("Actual native local historical replay differs")
            # Full evaluation report includes anchor identities, so compare the actual
            # result tree, not container representation identities.
            if arms["dense"]["evaluated"]["results"]!=arms["packed"]["evaluated"]["results"]:
                raise RuntimeError("Actual native live evaluation differs")
            sizes=dict(dense=dense.stat().st_size,packed=packed.stat().st_size)
            print(seed,pack,sizes,arms["dense"]["replay"]["end"],flush=True)
            return dict(seed=seed,source_sha256=source,initial_restored=True,old_training=pre,new_training=new,
                        historical_bank=raw,bank_sha256=bank_sha,logical_anchor=dense_logical,novel_pilot=pilot,
                        encoded_frame_hex=frame.hex(),
                        pack=pack,pack_seconds=pack_seconds,checkpoint_bytes=sizes,
                        checkpoint_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in [("dense",dense),("packed",packed)]},
                        dense_save_seconds=dense_save,packed_save_seconds=packed_save,native_save_validation={"dense":dense_v,"packed":packed_v},
                        arms=arms,corruption_rejected=2)
    finally:restore(initial,init)
    assert int(core.chemistry.tick)==clock


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output, unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_LOSSLESS_REPLAY_STORAGE_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
