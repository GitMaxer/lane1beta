"""Actual dtype-attested ordered-word delta against exact generic streaming."""
import argparse,hashlib,json,subprocess,sys,tempfile,time,zlib
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory
from tools.probes.cam_native_phase29 import exercise
from ziwago.research.cam_checkpoint_trajectory import compare_delta_candidates
from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta
from ziwago.research.cam_typed_checkpoint import attest_typed_storages
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def sha(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()

def process_worker(mode,b,t,d,r,ba=None,ta=None):
    before=time.perf_counter()
    kw=dict(reference_attestation=ba,target_attestation=ta) if mode=="typed" else {}
    receipt=create_stream_delta(b,t,d,adjacent_refs=True,**kw);encode_seconds=time.perf_counter()-before
    before=time.perf_counter();decoded=reconstruct_stream_delta(b,d,r,trusted_base_sha256=receipt["base_sha256"],
        trusted_target_sha256=receipt["target_sha256"],trusted_delta_sha256=receipt["archive_sha256"])
    return dict(codec=receipt,encode_seconds=encode_seconds,decode_seconds=time.perf_counter()-before,exact=sha_file(t)==sha_file(r)==decoded["sha256"])

def attest(b,t):
    before=time.perf_counter();bp=torch.load(b,map_location="cpu",weights_only=True);tp=torch.load(t,map_location="cpu",weights_only=True)
    ba=attest_typed_storages(bp,b,trusted_sha256=sha_file(b),disposable=True)
    ta=attest_typed_storages(tp,t,trusted_sha256=sha_file(t),disposable=True)
    return ba,ta,time.perf_counter()-before
def run(seed):
    c,old,*_=_build_forks(seed);wave,*_=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        with tempfile.TemporaryDirectory(prefix="cam_stream_native_") as folder:
            p=Path(folder);states=[];anchors=[];paths=[];training=[]
            for i,group in ((1,old),(2,wave[:4])):
                make,indices=curriculum(c,group,1,"cam_stream_actual")
                common=c.export_runtime_state();anchor=data_sha256(common)
                pilot,plan=_wave(c,make,indices,i,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
                restore(common,anchor)
                t,_=_wave(c,make,indices,i,anchor,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,t)
                training.append(t);state=c.export_runtime_state();digest=data_sha256(state);path=p/f"native-{i}.pt"
                c.save_self_contained_checkpoint(path);restore(state,digest);states.append(state);anchors.append(digest);paths.append(path)
            b,t=paths;arms={}
            ba,ta,attestation_seconds=attest(b,t)
            order=("generic","typed") if seed%4==1 else ("typed","generic")
            for mode in order:
                d=p/f"{mode}.delta";r=p/f"{mode}.pt";receipt=process_worker(mode,b,t,d,r,ba,ta)
                restore(states[-1],anchors[-1]);v=c.load_self_contained_checkpoint(r)
                s=c.export_runtime_state();s["core"].pop("loaded_checkpoint_path",None)
                arms[mode]=dict(receipt=receipt,runtime_sha256=data_sha256(s),validation=v,native=exercise(c))
            assert all(arms["generic"][k]==arms["typed"][k] for k in ("native","runtime_sha256","validation"))
            assert arms["typed"]["receipt"]["codec"]["archive_bytes"]<=arms["generic"]["receipt"]["codec"]["archive_bytes"]
            return dict(seed=seed,source_sha256=source,training=training,base_bytes=b.stat().st_size,target_bytes=t.stat().st_size,
              independent_zlib_bytes=len(zlib.compress(t.read_bytes(),6)),arms=arms,benchmark_order=order,initial_restored=True,attestation_seconds=attestation_seconds,base_attested_members=len(ba.members),target_attested_members=len(ta.members))
    finally:restore(origin,init)

def large_generic():
    with tempfile.TemporaryDirectory(prefix="cam_ordered_generic_") as folder:
        p=Path(folder);b=p/"base.pt";t=p/"target.pt"
        g=torch.Generator().manual_seed(759)
        x=torch.randn(2*1024*1024,generator=g);y=torch.randn(2*1024*1024,generator=g).half()
        torch.save({"weights":x,"half":y},b)
        x+=.0001;y+=.001
        torch.save({"weights":x,"half":y},t)
        ba,ta,secs=attest(b,t);arms={}
        for mode in ("generic","typed"):
            arms[mode]=process_worker(mode,b,t,p/f"{mode}.delta",p/f"{mode}.pt",ba,ta)
        assert arms["typed"]["codec"]["archive_bytes"]<=arms["generic"]["codec"]["archive_bytes"]
        return dict(label="synthetic_generic_float32_float16_not_native_G3",base_bytes=b.stat().st_size,target_bytes=t.stat().st_size,arms=arms,
                    base_attested_members=len(ba.members),target_attested_members=len(ta.members),attestation_seconds=secs)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[761,769,773]);p.add_argument("--out",type=Path);p.add_argument("--large",action="store_true");a=p.parse_args()
    if a.out is None or a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_TYPED_ORDERED_STREAM_DELTA",fixtures=rows,large_generic=large_generic() if a.large else None,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
