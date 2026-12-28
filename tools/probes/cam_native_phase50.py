"""Actual native dense/bytes/uint8 checkpoint frame round-trip, no G3."""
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


def raw_bytes_equal(envelope,exact_bytes,legacy):
    return (envelope["frame_storage"].dtype==torch.uint8 and envelope["frame_storage"].numpy().tobytes()==exact_bytes
            and envelope["frame_lengths"]==tuple(map(len,legacy["frames"])))

def run(seed,count=8):
    c,*_=_build_forks(seed)
    spec=list(SPECS) if count==8 else [(f"cuefam{i%10} {SPECS[i//10][0]}",SPECS[(i+3)%8][1]) for i in range(count)]
    pairs=[TokenizedDialogPair("cam_l_explicit_synthetic_presentation",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in spec]
    declarations=tuple((f"trajectory-{i//4}",i%4) for i in range(len(pairs)))
    source=runtime_source_sha256();origin=c.export_runtime_state();sha=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=c.export_runtime_state();post=data_sha256(anchor)
        h=c.life.hippo.episodic
        if len(h.episodes)!=count:raise RuntimeError("Actual native terminal count mismatch")
        with tempfile.TemporaryDirectory(prefix="cam_checkpoint_uint8_") as d:
            native=Path(d)/"native.pt";legacy=Path(d)/"legacy.pt";packed=Path(d)/"uint8.pt";bad=Path(d)/"bad.pt"
            t=time.perf_counter();native_validation=c.save_self_contained_checkpoint(native);native_save=time.perf_counter()-t
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            if _identity(c)!=post:raise RuntimeError("Exact pre-save owner was not restored")
            t=time.perf_counter();legacy_validation=c.save_self_contained_checkpoint(legacy,episode_frames=True);legacy_save=time.perf_counter()-t
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            assert _identity(c)==post
            t=time.perf_counter();packed_validation=c.save_self_contained_checkpoint(packed,episode_frames=True,episode_frame_storage="uint8");packed_save=time.perf_counter()-t
            dense_payload=torch.load(native,map_location="cpu",weights_only=True)
            envelope=torch.load(packed,map_location="cpu",weights_only=True)
            restored=unpack_checkpoint_payload(envelope)
            legacy_envelope=torch.load(legacy,map_location="cpu",weights_only=True)
            legacy_payload=unpack_checkpoint_payload(legacy_envelope)
            assert data_sha256(restored)==data_sha256(legacy_payload)
            exact_bytes=b"".join(legacy_envelope["frames"])
            assert raw_bytes_equal(envelope,exact_bytes,legacy_envelope)
            legacy_sha=hashlib.sha256(legacy.read_bytes()).hexdigest()
            del legacy_payload,legacy_envelope
            if data_sha256(dense_payload)!=data_sha256(restored):raise RuntimeError("Exact on-disk native checkpoint differs")
            digest=data_sha256(restored);frame_bytes=int(envelope["frame_storage"].numel());archive_sha=hashlib.sha256(packed.read_bytes()).hexdigest()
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
            # Internally malformed native storage with a correct outer digest.
            for label,mutate in (
                ("frame_content",lambda e:e["frame_storage"].__setitem__(12,int(e["frame_storage"][12])^1)),
                ("frame_lengths",lambda e:e.__setitem__("frame_lengths",e["frame_lengths"][:-1]+(e["frame_lengths"][-1]+1,))),
                ("frame_dtype",lambda e:e.__setitem__("frame_storage",e["frame_storage"].float())),
                ("frame_extra_storage",lambda e:e.__setitem__("frame_storage",torch.cat([e["frame_storage"],torch.zeros(1,dtype=torch.uint8)])[:-1])),
            ):
                damaged=torch.load(packed,map_location="cpu",weights_only=True);mutate(damaged);torch.save(damaged,bad);del damaged
                try:c.load_self_contained_checkpoint(bad,allow_episode_frames=True,trusted_sha256=hashlib.sha256(bad.read_bytes()).hexdigest())
                except (ValueError,RuntimeError) as exc:rejected.append(dict(label=label,reason=str(exc)))
                else:raise RuntimeError("Invalid actual uint8 checkpoint accepted")
                assert _identity(c)==before
            def loaded(path,**kwargs):
                c.load_runtime_state(anchor,remove_missing_attributes=True)
                t=time.perf_counter();v=c.load_self_contained_checkpoint(path,**kwargs);load_seconds=time.perf_counter()-t
                # File name differs by treatment; exclude only that metadata.
                state=c.export_runtime_state();state["core"].pop("loaded_checkpoint_path",None)
                return dict(validation=v,normalized_runtime_sha256=data_sha256(state),load_seconds=load_seconds,native=exercise(c))
            ordinary=loaded(native);legacy_run=loaded(legacy,allow_episode_frames=True,trusted_sha256=legacy_sha);framed=loaded(packed,allow_episode_frames=True,trusted_sha256=archive_sha)
            assert all(ordinary[k]==legacy_run[k]==framed[k] for k in ("normalized_runtime_sha256","native","validation"))
            if ordinary["normalized_runtime_sha256"]!=framed["normalized_runtime_sha256"] or ordinary["native"]!=framed["native"]:
                raise RuntimeError("Exact native checkpoint restoration differs")
            return dict(seed=seed,count=count,source_sha256=source,manifest=manifest,chronology=chrono,
                        checkpoint_logical_sha256=digest,packed_file_sha256=archive_sha,
                        native_file_bytes=native.stat().st_size,legacy_file_bytes=legacy.stat().st_size,packed_file_bytes=packed.stat().st_size,frame_bytes=frame_bytes,legacy_file_sha256=legacy_sha,exact_carrier_bytes=True,
                        native_save_seconds=native_save,packed_save_seconds=packed_save,native_validation=native_validation,
                        packed_validation=packed_validation,legacy_validation=legacy_validation,legacy_save_seconds=legacy_save,rejected=rejected,ordinary=ordinary,framed=framed,legacy=legacy_run)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Original native receiver not restored")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[181,191,193])
    p.add_argument("--counts",type=int,choices=[8,32],nargs="+",default=[8,32]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.counts)!=len(set(a.counts)):
        p.error("Unused output and unique bounded conditions")
    rows=[]
    for seed in a.seeds:
        for count in a.counts:
            r=run(seed,count);rows.append(r)
            print(seed,count,r["native_file_bytes"],r["packed_file_bytes"],r["ordinary"]["native"]["transitions"],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_UINT8_FRAME_CHECKPOINT_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
