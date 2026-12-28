"""Actual self-contained checkpoint opt-in frame round-trip, no G3."""
from __future__ import annotations
import argparse,hashlib,json,tempfile,time
from pathlib import Path
import torch

from tools.probes.cam_native_phase29 import exercise
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_checkpoint_frames import unpack_checkpoint_payload
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def run(seed,count=8):
    c,*_=_build_forks(seed)
    spec=list(SPECS) if count==8 else [(f"cuefam{i%10} {SPECS[i//10][0]}",SPECS[(i+3)%8][1]) for i in range(count)]
    pairs=[TokenizedDialogPair("cam_xxxi_explicit_synthetic_presentation",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in spec]
    declarations=tuple((f"trajectory-{i//4}",i%4) for i in range(len(pairs)))
    source=runtime_source_sha256();origin=c.export_runtime_state();sha=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=c.export_runtime_state();post=data_sha256(anchor)
        h=c.life.hippo.episodic
        if len(h.episodes)!=count:raise RuntimeError("Actual native terminal count mismatch")
        with tempfile.TemporaryDirectory(prefix="cam_checkpoint_frames_") as d:
            native=Path(d)/"native.pt";packed=Path(d)/"frames.pt";bad=Path(d)/"bad.pt"
            t=time.perf_counter();native_validation=c.save_self_contained_checkpoint(native);native_save=time.perf_counter()-t
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            if _identity(c)!=post:raise RuntimeError("Exact pre-save owner was not restored")
            t=time.perf_counter();packed_validation=c.save_self_contained_checkpoint(packed,episode_frames=True);packed_save=time.perf_counter()-t
            dense_payload=torch.load(native,map_location="cpu",weights_only=True)
            envelope=torch.load(packed,map_location="cpu",weights_only=True)
            restored=unpack_checkpoint_payload(envelope)
            if data_sha256(dense_payload)!=data_sha256(restored):raise RuntimeError("Exact on-disk native checkpoint differs")
            digest=data_sha256(restored);frame_bytes=sum(map(len,envelope["frames"]));archive_sha=hashlib.sha256(packed.read_bytes()).hexdigest()
            del dense_payload,restored,envelope
            before=_identity(c)
            rejected=[]
            for label,path,kwargs in [
                ("no_optin",packed,{}),
                ("missing_sha",packed,{"allow_episode_frames":True}),
                ("wrong_sha",packed,{"allow_episode_frames":True,"trusted_sha256":"0"*64}),
                ("mmap",packed,{"allow_episode_frames":True,"trusted_sha256":archive_sha,"mmap":True})]:
                try:c.load_self_contained_checkpoint(path,**kwargs)
                except (ValueError,RuntimeError) as exc:rejected.append(dict(label=label,reason=str(exc)))
                else:raise RuntimeError("Frame checkpoint was unexpectedly loaded")
                if _identity(c)!=before:raise RuntimeError("Rejected checkpoint mutated native owner")
            # Modify actual packed checkpoint frame bytes and recompute outer file
            # identity. This isolates internal logical reconstruction validation
            # from the independent external archive SHA check.
            tampered=torch.load(packed,map_location="cpu",weights_only=True)
            tampered["episode_sha256"]="0"*64;torch.save(tampered,bad)
            del tampered
            try:c.load_self_contained_checkpoint(bad,allow_episode_frames=True,trusted_sha256=hashlib.sha256(bad.read_bytes()).hexdigest())
            except (ValueError,RuntimeError) as exc:rejected.append(dict(label="logical_tampering",reason=str(exc)))
            else:raise RuntimeError("Logical frame corruption admitted")
            if _identity(c)!=before:raise RuntimeError("Logical rejection mutated native owner")
            def loaded(path,**kwargs):
                c.load_runtime_state(anchor,remove_missing_attributes=True)
                t=time.perf_counter();v=c.load_self_contained_checkpoint(path,**kwargs);load_seconds=time.perf_counter()-t
                # File name differs by treatment; exclude only that metadata.
                state=c.export_runtime_state();state["core"].pop("loaded_checkpoint_path",None)
                return dict(validation=v,normalized_runtime_sha256=data_sha256(state),load_seconds=load_seconds,native=exercise(c))
            ordinary=loaded(native);framed=loaded(packed,allow_episode_frames=True,trusted_sha256=archive_sha)
            if ordinary["normalized_runtime_sha256"]!=framed["normalized_runtime_sha256"] or ordinary["native"]!=framed["native"]:
                raise RuntimeError("Exact native checkpoint restoration differs")
            return dict(seed=seed,count=count,source_sha256=source,manifest=manifest,chronology=chrono,
                        checkpoint_logical_sha256=digest,packed_file_sha256=archive_sha,
                        native_file_bytes=native.stat().st_size,packed_file_bytes=packed.stat().st_size,frame_bytes=frame_bytes,
                        native_save_seconds=native_save,packed_save_seconds=packed_save,native_validation=native_validation,
                        packed_validation=packed_validation,rejected=rejected,ordinary=ordinary,framed=framed)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Original native receiver not restored")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--counts",type=int,choices=[8,32],nargs="+",default=[8,32]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.counts)!=len(set(a.counts)):
        p.error("Unused output and unique bounded conditions")
    rows=[]
    for seed in a.seeds:
        for count in a.counts:
            r=run(seed,count);rows.append(r)
            print(seed,count,r["native_file_bytes"],r["packed_file_bytes"],r["ordinary"]["native"]["transitions"],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_FRAME_CHECKPOINT_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
