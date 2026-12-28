"""Actual native episode whole-row frames, portable exact same-owner restore."""
from __future__ import annotations
import argparse,gc,json,tempfile,time,hashlib
from pathlib import Path
import torch

from tools.probes.cam_native_phase29 import exercise
from tools.probes.cam_native_phase21 import SPECS,MODULES,MODE,_build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_packed_episode import install_packed_bank,unpack_packed_bank
from ziwago.research.cam_episode_frames import install_frame_bank,write_archive
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def run(seed,order="contiguous"):
    c,*_=_build_forks(seed)
    pairs=[TokenizedDialogPair("cam_xxx_explicit_synthetic_presentation",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in SPECS]
    declarations=tuple((f"trajectory-{i%2}",i//2) if order=="interleaved" else (f"trajectory-{i//4}",i%4) for i in range(len(pairs)))
    source=runtime_source_sha256();origin=c.export_runtime_state();sha=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        post=_identity(c);digest=data_sha256(c.life.hippo.episodic.episodes)
        with tempfile.TemporaryDirectory(prefix="cam_episode_frame_") as d:
            anchor=Path(d)/"anchor.pt";archive=Path(d)/"episodes.zepf";bad=Path(d)/"bad.zepf"
            torch.save(c.export_runtime_state(),anchor)
            def restore():
                c.load_runtime_state(torch.load(anchor,map_location="cpu",weights_only=True),remove_missing_attributes=True)
                if _identity(c)!=post:raise RuntimeError("Exact native frame anchor failed")
                gc.collect()
                return c.life.hippo.episodic
            t=time.perf_counter();dense=exercise(c);dense_seconds=time.perf_counter()-t
            arms=[]
            for mode in ("descriptor","frame","archive"):
                h=restore()
                if mode=="archive":
                    raw=archive.read_bytes();bad.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
                    before=_identity(c)
                    try:install_frame_bank(h,expected_sha256=digest,archive_path=bad,disposable=True)
                    except ValueError as exc:
                        if "checksum" not in str(exc):raise
                    else:raise RuntimeError("Corrupt native archive accepted")
                    if _identity(c)!=before:raise RuntimeError("Corrupt archive changed native state")
                t=time.perf_counter()
                storage=(install_packed_bank(h,expected_sha256=digest,disposable=True) if mode=="descriptor" else
                         install_frame_bank(h,expected_sha256=digest,archive_path=archive if mode=="archive" else None,disposable=True))
                pack_seconds=time.perf_counter()-t
                try:
                    if mode=="frame":
                        archive_bytes=write_archive(archive,h.episodes,expected_sha256=digest)
                        archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest()
                    h.episodes.materialized_rows=0
                    t=time.perf_counter();result=exercise(c);seconds=time.perf_counter()-t
                    if result!=dense:raise RuntimeError("Actual native frame read/SWR mismatched")
                    arms.append(dict(mode=mode,storage=storage,pack_seconds=pack_seconds,read_seconds=seconds,
                                     materialized_rows=h.episodes.materialized_rows,native=result))
                finally:unpack_packed_bank(h,expected_sha256=digest,disposable=True)
                assert data_sha256(h.episodes)==digest
            return dict(seed=seed,order=order,source_sha256=source,manifest=manifest,chronology=chrono,
                        archive_bytes=archive_bytes,archive_sha256=archive_sha,corruption_rejected=True,
                        dense_seconds=dense_seconds,native_dense=dense,arms=arms)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True)
        if _identity(c)!=sha:raise RuntimeError("Original native receiver not restored")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--orders",choices=["contiguous","interleaved"],nargs="+",default=["contiguous","interleaved"])
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)) or len(a.orders)!=len(set(a.orders)):
        p.error("Unused output and unique bounded conditions")
    rows=[]
    for seed in a.seeds:
        for order in a.orders:
            r=run(seed,order);rows.append(r)
            print(seed,order,r["native_dense"]["transitions"],[(x["mode"],x["storage"]["packed_tree_accounted_bytes"],x["read_seconds"]) for x in r["arms"]],r["archive_bytes"],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_FRAME_ARCHIVE_DIAGNOSTIC_NOT_ACCEPTED",fixtures=rows,G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
