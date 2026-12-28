"""Actual native small checkpoints and separate >64 MiB generic ZIP streaming benchmark."""
import argparse,hashlib,json,subprocess,sys,tempfile,time,zlib
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory
from tools.probes.cam_native_phase29 import exercise
from ziwago.research.cam_checkpoint_trajectory import compare_delta_candidates
from ziwago.research.cam_checkpoint_stream import create_stream_delta,reconstruct_stream_delta
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def sha(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()

def process_worker(mode,b,t,d,r):
    # Fresh process isolates prior PyTorch allocations, same interpreter
    # and module imports for both. Linux ru_maxrss reports peak process RSS.
    out=subprocess.check_output([sys.executable,"-m","tools.probes.cam_stream_worker","--mode",mode,
        "--files",str(b),str(t),str(d),str(r)],text=True)
    return json.loads(out)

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
            order=("stream","neighbor","bounded") if seed==397 else ("bounded","neighbor","stream") if seed==401 else ("neighbor","stream","bounded")
            for mode in order:
                d=p/f"{mode}.delta";r=p/f"{mode}.pt";receipt=process_worker(mode,b,t,d,r)
                restore(states[-1],anchors[-1]);v=c.load_self_contained_checkpoint(r)
                s=c.export_runtime_state();s["core"].pop("loaded_checkpoint_path",None)
                arms[mode]=dict(receipt=receipt,runtime_sha256=data_sha256(s),validation=v,native=exercise(c))
            assert all(arms["stream"][k]==arms[m][k] for m in ("bounded","neighbor") for k in ("native","runtime_sha256","validation"))
            assert arms["neighbor"]["receipt"]["codec"]["archive_bytes"]<=arms["stream"]["receipt"]["codec"]["archive_bytes"]
            return dict(seed=seed,source_sha256=source,training=training,base_bytes=b.stat().st_size,target_bytes=t.stat().st_size,
              independent_zlib_bytes=len(zlib.compress(t.read_bytes(),6)),arms=arms,benchmark_order=order,initial_restored=True)
    finally:restore(origin,init)

def large_generic():
    # Deliberately separate synthetic Torch ZIP workload, NOT native G3.
    with tempfile.TemporaryDirectory(prefix="cam_stream_generic_") as folder:
        p=Path(folder);b=p/"base.pt";t=p/"target.pt";d=p/"large.delta";r=p/"restored.pt"
        gen=torch.Generator().manual_seed(397)
        x=torch.randn(17*1024*1024,generator=gen);y=torch.randn(2*1024*1024,generator=gen)
        torch.save({"weights":x,"other":y,"step":1},b)
        x[:65536]+=0.01;x[5*1024*1024:5*1024*1024+65536]*=.99
        torch.save({"new":torch.ones(32),"weights":x,"other":y,"step":2},t)
        arms={}
        for mode in ("stream","neighbor"):
            d=p/f"{mode}.delta";r=p/f"{mode}.pt";receipt=process_worker(mode,b,t,d,r)
            assert t.stat().st_size>64*1024*1024 and sha_file(t)==sha_file(r)
            arms[mode]=receipt
        assert arms["neighbor"]["codec"]["archive_bytes"]<=arms["stream"]["codec"]["archive_bytes"]
        return dict(label="synthetic_generic_torch_storage_not_native_G3",base_bytes=b.stat().st_size,target_bytes=t.stat().st_size,arms=arms)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[397,401,409]);p.add_argument("--out",type=Path);p.add_argument("--large",action="store_true");a=p.parse_args()
    if a.out is None or a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_STREAMING_CHECKPOINT_DELTA",fixtures=rows,large_generic=large_generic() if a.large else None,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
