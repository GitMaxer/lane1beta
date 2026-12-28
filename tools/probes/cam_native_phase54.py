"""Actual native full checkpoint trajectory lossless archive deltas."""
import argparse,hashlib,json,tempfile,time,zlib
from pathlib import Path
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory
from tools.probes.cam_native_phase29 import exercise
from ziwago.research.cam_checkpoint_trajectory import encode_delta,decode_delta,inspect_delta,create_delta_file,reconstruct_delta_file,compare_delta_candidates
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity

def sha(x):return hashlib.sha256(x).hexdigest()

def run(seed):
    c,old,*_=_build_forks(seed);wave,*_=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        with tempfile.TemporaryDirectory(prefix="cam_trajectory_") as folder:
            root=Path(folder);states=[];anchors=[];paths=[];raw=[];validation=[];training=[]
            def snap(i):
                state=c.export_runtime_state();digest=data_sha256(state);p=root/f"snapshot-{i}.pt"
                v=c.save_self_contained_checkpoint(p);data=p.read_bytes()
                states.append(state);anchors.append(digest);paths.append(p);raw.append(data);validation.append(v)
                restore(state,digest)
            # A real native warmup is necessary because the factory fixture
            # has no trained decoder column mapping and must not be saved as
            # a valid self-contained checkpoint. No compatibility bypass.
            make,indices=curriculum(c,old,1,"cam_native_trajectory_warmup")
            pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
            restore(origin,init)
            warmup,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan)
            _same_exposure(pilot,warmup);snap(0)
            for i,group in ((1,wave[:4]),(2,wave[4:8])):
                make,indices=curriculum(c,group,1,"cam_native_trajectory")
                pilot,plan=_wave(c,make,indices,i+1,anchors[-1],source,policy=POLICIES["native"],contrast=0.,pilot=True)
                restore(states[-1],anchors[-1])
                t,_=_wave(c,make,indices,i+1,anchors[-1],source,policy=POLICIES["native"],contrast=.5,plan=plan)
                _same_exposure(pilot,t);training.append(t);snap(i)
            compressed_payloads=[zlib.compress(x,6) for x in raw]
            assert all(zlib.decompress(v)==x for x,v in zip(raw,compressed_payloads,strict=True))
            compressed=list(map(len,compressed_payloads));base_archive=root/"base.zlib";base_archive.write_bytes(compressed_payloads[0])
            recovered_base=root/"base-recovered.pt";recovered_base.write_bytes(zlib.decompress(base_archive.read_bytes()))
            assert recovered_base.read_bytes()==raw[0]
            results=[];previous=recovered_base.read_bytes()
            for i in (1,2):
                start=time.perf_counter();delta,candidates=compare_delta_candidates(previous,raw[i]);enc_time=time.perf_counter()-start
                stats=inspect_delta(delta);expected=dict(trusted_base_sha256=sha(previous),trusted_target_sha256=sha(raw[i]),trusted_delta_sha256=sha(delta))
                start=time.perf_counter();reconstructed=decode_delta(previous,delta,**expected);dec_time=time.perf_counter()-start
                assert reconstructed==raw[i]
                copied=root/f"restored-{i}.pt";delta_path=root/f"trajectory-{i}.camdelta"
                previous_path=recovered_base if i==1 else root/f"restored-{i-1}.pt"
                assert create_delta_file(previous_path,paths[i],delta_path)==stats and delta_path.read_bytes()==delta
                receipt=reconstruct_delta_file(previous_path,delta_path,copied,**expected)
                assert copied.read_bytes()==reconstructed and receipt["sha256"]==sha(reconstructed)
                try:reconstruct_delta_file(previous_path,delta_path,copied,**expected)
                except FileExistsError:assert copied.read_bytes()==reconstructed
                else:raise RuntimeError("Archive unexpectedly overwrote receiver")
                reference,fixed_candidates=compare_delta_candidates(raw[0],raw[i]);fixed=inspect_delta(reference)
                assert decode_delta(raw[0],reference,trusted_base_sha256=sha(raw[0]),trusted_target_sha256=sha(raw[i]),trusted_delta_sha256=sha(reference))==raw[i]
                rejected=[]
                def reject(label,b,d,kwargs):
                    try:decode_delta(b,d,**kwargs)
                    except (ValueError,RuntimeError) as exc:rejected.append(dict(label=label,reason=str(exc)))
                    else:raise RuntimeError("Malformed trajectory accepted")
                reject("base",previous[:-1]+bytes([previous[-1]^1]),delta,expected)
                reject("delta",previous,delta[:-1]+bytes([delta[-1]^1]),expected)
                reject("target",previous,delta,dict(expected,trusted_target_sha256="0"*64))
                mut=delta+b"x";reject("trailing_outer_attested",previous,mut,dict(expected,trusted_delta_sha256=sha(mut)))
                mut=delta[:8]+b"\x00\x00\x00\x00"+delta[12:];reject("header_extent_outer_attested",previous,mut,dict(expected,trusted_delta_sha256=sha(mut)))
                mut=delta[:-1]+bytes([delta[-1]^1]);reject("corrupt_segment_outer_attested",previous,mut,dict(expected,trusted_delta_sha256=sha(mut)))
                def load(p):
                    restore(states[i],anchors[i]);v=c.load_self_contained_checkpoint(p)
                    normalized=c.export_runtime_state();normalized["core"].pop("loaded_checkpoint_path",None)
                    return dict(validation=v,runtime_sha256=data_sha256(normalized),native=exercise(c))
                dense=load(paths[i]);rebuilt=load(copied)
                assert dense==rebuilt
                results.append(dict(index=i,chain=stats,fixed_base=fixed,chain_candidates=candidates,fixed_candidates=fixed_candidates,encode_seconds=enc_time,decode_seconds=dec_time,exact_file=True,exclusive_write_verified=True,
                    ordinary=dense,restored=rebuilt,rejected=rejected))
                previous=reconstructed
                print(seed,i,len(raw[i]),compressed[i],stats["archive_bytes"],fixed["archive_bytes"],flush=True)
            return dict(seed=seed,source_sha256=source,initial_restored=True,native_file_bytes=list(map(len,raw)),
                native_file_sha256=list(map(sha,raw)),independent_zlib_bytes=compressed,compressed_base_verified=True,all_independent_zlib_exact=True,warmup=warmup,training=training,results=results)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[251,257,263]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and new output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_FULL_CHECKPOINT_TRAJECTORY_DELTA",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
