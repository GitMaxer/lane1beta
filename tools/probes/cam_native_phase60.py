"""Combined exact native storage workflow: event bank + episode frames + reference delta."""
import argparse,hashlib,json,tempfile,zlib
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from tools.probes.cam_native_phase49 import capture
from tools.probes.cam_native_phase36 import mistake_wave
from tools.probes.cam_native_phase29 import exercise
from ziwago.research.cam_mistake_projector import MistakePolicy
from ziwago.research.cam_replay_codec import pack_native_replay_bank,decode_event_bank
from ziwago.research.cam_episode_frames import install_frame_bank
from ziwago.research.cam_packed_episode import unpack_packed_bank
from ziwago.research.cam_checkpoint_trajectory import encode_delta,decode_delta,inspect_delta
from ziwago.research.cam_projector_replay import ReplayPolicy,apply_projector_replay
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def sha(x):return hashlib.sha256(x).hexdigest()

def run(seed,load):
    c,old,*_=_build_forks(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    def normalized(bank_sha):
        state=c.export_runtime_state();state["core"].pop("loaded_checkpoint_path",None)
        bank=state["spiking_language_loop"]["cam_event_replay_bank"]
        if type(bank) is dict:state["spiking_language_loop"]["cam_event_replay_bank"]=decode_event_bank(bank,expected_sha256=bank_sha)
        return data_sha256(state)
    try:
        with tempfile.TemporaryDirectory(prefix="cam_combined_exact_") as folder:
            root=Path(folder);reference=root/"reference.pt";dense=root/"dense.pt";combined=root/"combined.pt";rebuilt=root/"rebuilt.pt"
            make,indices=curriculum(c,old,1,"cam_combined_history")
            pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
            restore(origin,init)
            old_train=capture(c,make,indices,init,source,plan);_same_exposure(pilot,old_train)
            loop=c.spiking_language_loop;bank_sha=data_sha256(loop.cam_event_replay_bank)
            old_state=c.export_runtime_state();old_anchor=data_sha256(old_state)
            c.save_self_contained_checkpoint(reference);restore(old_state,old_anchor)
            new=None
            if load==32:
                make,indices=curriculum(c,wave,1,"cam_combined_new")
                pilot,plan=_wave(c,make,indices,2,old_anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
                restore(old_state,old_anchor)
                new=mistake_wave(c,make,indices,2,old_anchor,source,plan,MistakePolicy("observe"));_same_exposure(pilot,new)
            assert len(c.life.hippo.episodic.episodes)==load and data_sha256(loop.cam_event_replay_bank)==bank_sha
            state=c.export_runtime_state();anchor=data_sha256(state);logical=normalized(bank_sha);episode_sha=data_sha256(c.life.hippo.episodic.episodes)
            c.save_self_contained_checkpoint(dense);restore(state,anchor)
            pack=pack_native_replay_bank(c,expected_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,storage_format="uint8",disposable=True)
            assert normalized(bank_sha)==logical
            packed_state=c.export_runtime_state();packed_anchor=data_sha256(packed_state)
            c.save_self_contained_checkpoint(combined,episode_frames=True,episode_frame_storage="uint8")
            archive=combined.read_bytes();base=reference.read_bytes();delta=encode_delta(base,archive);delta_stats=inspect_delta(delta)
            exact=decode_delta(base,delta,trusted_base_sha256=sha(base),trusted_target_sha256=sha(archive),trusted_delta_sha256=sha(delta))
            assert exact==archive;rebuilt.write_bytes(exact)
            arms={}
            for mode in ("dense","combined","combined_runtime_frames"):
                restore(state,anchor) if mode=="dense" else restore(packed_state,packed_anchor)
                p=dense if mode=="dense" else rebuilt
                validation=c.load_self_contained_checkpoint(p,**({} if mode=="dense" else {"allow_episode_frames":True,"trusted_sha256":sha(archive)}))
                assert normalized(bank_sha)==logical and data_sha256(c.life.hippo.episodic.episodes)==episode_sha
                h=c.life.hippo.episodic;storage=None
                if mode=="combined_runtime_frames":storage=install_frame_bank(h,expected_sha256=episode_sha,disposable=True)
                try:native=exercise(c)
                finally:
                    if mode=="combined_runtime_frames":unpack_packed_bank(h,expected_sha256=episode_sha,disposable=True)
                replay=apply_projector_replay(c,policy=ReplayPolicy("error",budget=16,seed=seed),expected_bank_sha256=bank_sha,
                    anchor_sha256=_identity(c),source_sha256=source,disposable=True)
                arms[mode]=dict(validation=validation,storage=storage,native=native,replay=replay,normalized_after=normalized(bank_sha))
                if mode!="dense":assert all(arms["dense"][k]==arms[mode][k] for k in ("native","replay","normalized_after","validation"))
            sizes=dict(dense=dense.stat().st_size,combined=combined.stat().st_size,reference=reference.stat().st_size,delta=len(delta),
                dense_zlib=len(zlib.compress(dense.read_bytes(),6)),combined_zlib=len(zlib.compress(archive,6)),reference_zlib=len(zlib.compress(base,6)))
            # Separate compressed-base incremental footprint from entire raw
            # checkpoint, and from two independently compressed files.
            sizes.update(reference_zlib_plus_delta=sizes["reference_zlib"]+sizes["delta"],
                independent_zlib_pair=sizes["reference_zlib"]+sizes["combined_zlib"])

            print(seed,load,sizes,flush=True)
            return dict(seed=seed,load=load,source_sha256=source,bank_sha256=bank_sha,episode_sha256=episode_sha,logical_anchor=logical,
                old_training=old_train,new_training=new,pack=pack,sizes=sizes,delta=delta_stats,reconstructed_archive_exact=True,arms=arms,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[359,367,373]);p.add_argument("--loads",type=int,nargs="+",choices=[8,32],default=[8,32]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s,l) for s in a.seeds for l in a.loads]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_COMBINED_EXACT_STORAGE",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
