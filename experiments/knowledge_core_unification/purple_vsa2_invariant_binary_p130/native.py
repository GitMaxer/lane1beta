"""Actual BPE evidence, lossless compressed binding snapshot comparison."""
import argparse,json,random,time,statistics,zlib
from pathlib import Path
from hashlib import sha256
import numpy as np
from .fixture import fixture
from .pack import pack,unpack,restore,_unzip
from ..purple_vsa2_invariant_persistence_p123.persist import LIMIT
from ..hkb.body import _receipt
from ..hkb.contract import decode
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10467,10469)

def run(core,seed,n):
    owner,p,points,F=fixture(core,seed,n);raw=p.snapshot();base=zlib.compress(raw,9);compact=pack(p)
    assert _unzip(base,LIMIT)==raw and unpack(compact)==raw
    times={k:[] for k in ("zlib_encode","zlib_decode","pack_encode","pack_decode")}
    for _ in range(20):
        for k,f in (("zlib_encode",lambda:zlib.compress(raw,9)),("zlib_decode",lambda:_unzip(base,LIMIT)),
                    ("pack_encode",lambda:pack(p)),("pack_decode",lambda:unpack(compact))):
            start=time.perf_counter();z=f();times[k].append(time.perf_counter()-start)
    for b in (compact[:-1],compact+b"junk",compact[:8]+bytes([compact[8]^1])+compact[9:]):
        try:unpack(b)
        except (ValueError,KeyError,TypeError):pass
        else:raise AssertionError("corrupt compact envelope accepted")
    other=restore(compact,owner,expected_owner=owner.digest())
    assert other.snapshot()==p.snapshot()
    # Existing owner ancestry permits later revocation, with same
    # result as canonical uncompressed sidecar.
    _,body=owner.views();pin=_receipt(body._active[decode(F[0].packet)["source"]][0])
    owner.revise(revocations=(pin,),expected_digest=owner.digest())
    a=other.refresh(owner,expected_owner=owner.digest())
    b=p.refresh(owner,expected_owner=owner.digest())
    assert a.atlas.snapshot()==b.atlas.snapshot()
    med={k:statistics.median(v) for k,v in times.items()}
    return dict(seed=seed,cells=n,sources=4*n,physical_ticks=0,raw_bytes=len(raw),zlib_bytes=len(base),
                compact_bytes=len(compact),timing=med,exact=True,revocation_parity=True,
                gate=len(compact)<=.9*len(base) and med["pack_decode"]<=2*med["zlib_decode"])

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out=[]
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            for n in (12,48):
                r=run(core,seed,n);assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
                out.append(r);print(r,flush=True)
                a.out.write_text(json.dumps(dict(scope="P130_exact_invariant_snapshot_packing",runtime=runtime,assets=ASSETS,rows=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
