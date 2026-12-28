"""Actual native event block uint8 checkpoint storage, compared with bytes and dense."""
from __future__ import annotations
import argparse,hashlib,json,tempfile,time,zipfile
from pathlib import Path
import torch

from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_native_phase9 import (_build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate)
from tools.probes.cam_native_phase36 import mistake_wave
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_projector_replay import ReplayPolicy,apply_projector_replay
from ziwago.research.cam_replay_codec import pack_native_replay_bank,decode_event_bank,frame_payload_bytes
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
        make,indices=curriculum(core,wave,2,"cam_phase41_counterbalanced_train_repeated")
        pilot,plan=_wave(core,make,indices,2,old_sha,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(old_state,old_sha)
        new=mistake_wave(core,make,indices,2,old_sha,source,plan,MistakePolicy("observe"))
        _same_exposure(pilot,new)
        assert data_sha256(loop.cam_event_replay_bank)==bank_sha
        dense_state=core.export_runtime_state();dense_sha=data_sha256(dense_state);dense_logical=normalized(bank_sha)
        groups={"old":old,"new_train_probe":new_probe,"fresh":fresh}
        with tempfile.TemporaryDirectory(prefix="cam_replay_block_") as folder:
            paths={k:Path(folder)/(k+".pt") for k in ("dense","bytes","uint8")}
            states={"dense":dense_state};digests={"dense":dense_sha};packs={};saved={};times={}
            t=time.perf_counter();saved["dense"]=core.save_self_contained_checkpoint(paths["dense"]);times["dense"]=time.perf_counter()-t
            for kind in ("bytes","uint8"):
                restore(dense_state,dense_sha)
                t=time.perf_counter();pack=pack_native_replay_bank(core,expected_sha256=bank_sha,anchor_sha256=dense_sha,
                        source_sha256=source,storage_format=kind,disposable=True)
                pack_seconds=time.perf_counter()-t
                if normalized(bank_sha)!=dense_logical:raise RuntimeError("Packed actual native owner differs logically")
                states[kind]=core.export_runtime_state();digests[kind]=data_sha256(states[kind])
                encoded=loop.cam_event_replay_bank;frame=frame_payload_bytes(encoded)
                if kind=="bytes":corrupt={**encoded,"frame":frame[:-1]+bytes([frame[-1]^1])}
                else:
                    bad=encoded["frame"].clone();bad[-1]^=1;corrupt={**encoded,"frame":bad}
                for data,pin in [(corrupt,bank_sha),(encoded,"0"*64)]:
                    try:decode_event_bank(data,expected_sha256=pin)
                    except (ValueError,RuntimeError):pass
                    else:raise RuntimeError("Corruption/native bank pin admitted")
                packs[kind]=dict(**pack,pack_seconds=pack_seconds,encoded_frame_hex=frame.hex(),corruption_rejected=2)
                t=time.perf_counter();saved[kind]=core.save_self_contained_checkpoint(paths[kind]);times[kind]=time.perf_counter()-t
            if packs["bytes"]["encoded_frame_hex"]!=packs["uint8"]["encoded_frame_hex"]:
                raise RuntimeError("Storage format changes actual frame bytes")
            arms={}
            for name in paths:
                restore(states[name],digests[name])
                t=time.perf_counter();validation=core.load_self_contained_checkpoint(paths[name]);load_seconds=time.perf_counter()-t
                if normalized(bank_sha)!=dense_logical:raise RuntimeError("Native checkpoint roundtrip differs")
                if name!="dense" and frame_payload_bytes(loop.cam_event_replay_bank).hex()!=packs[name]["encoded_frame_hex"]:
                    raise RuntimeError("Restored physical frame differs")
                anchor=_identity(core)
                replay=apply_projector_replay(core,policy=ReplayPolicy("error",budget=16,seed=seed),
                    expected_bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
                evaluated=evaluate(core,groups,("native",))
                arms[name]=dict(validation=validation,load_seconds=load_seconds,replay=replay,
                                evaluated=evaluated,normalized_after=normalized(bank_sha))
            for name in ("bytes","uint8"):
                if arms["dense"]["replay"]!=arms[name]["replay"] or arms["dense"]["normalized_after"]!=arms[name]["normalized_after"]:
                    raise RuntimeError("Actual native local historical replay differs")
                if arms["dense"]["evaluated"]["results"]!=arms[name]["evaluated"]["results"]:
                    raise RuntimeError("Actual native live evaluation differs")
            sizes={k:p.stat().st_size for k,p in paths.items()}
            frame=bytes.fromhex(packs["uint8"]["encoded_frame_hex"]);zip_layout={}
            for name,path in paths.items():
                with zipfile.ZipFile(path) as archive:
                    metadata=next(z for z in archive.infolist() if z.filename.endswith("/data.pkl"))
                    prefix=metadata.filename[:-len("data.pkl")]
                    storages=[z for z in archive.infolist() if z.filename.startswith(prefix+"data/")]
                    # The exact compact frame must appear in a native uint8
                    # storage member, not only in the pickle byte-string graph.
                    matches=[z.filename for z in storages if z.file_size==len(frame) and archive.read(z)==frame]
                    zip_layout[name]=dict(data_pkl_bytes=metadata.file_size,storage_count=len(storages),
                        storage_bytes=sum(z.file_size for z in storages),exact_frame_storage_members=matches)
            if zip_layout["bytes"]["exact_frame_storage_members"] or not zip_layout["uint8"]["exact_frame_storage_members"]:
                raise RuntimeError("Unexpected serialization carrier of physical frame")
            print(seed,{k:{l:v for l,v in d.items() if l!="encoded_frame_hex"} for k,d in packs.items()},sizes,flush=True)
            return dict(seed=seed,source_sha256=source,initial_restored=True,old_training=pre,new_training=new,
                        historical_bank=raw,bank_sha256=bank_sha,logical_anchor=dense_logical,novel_pilot=pilot,
                        packs=packs,checkpoint_bytes=sizes,zip_layout=zip_layout,
                        checkpoint_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
                        native_save_seconds=times,native_save_validation=saved,arms=arms)
    finally:restore(initial,init)
    assert int(core.chemistry.tick)==clock


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output, unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_UINT8_REPLAY_STORAGE_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
