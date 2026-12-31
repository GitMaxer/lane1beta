"""Actual native input-only v2 bank storage codec comparison, not live performance."""
from __future__ import annotations
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from . import role_orientation as ro
from .role_orientation_interface import fit_pair,pair_fit_rows
from .scoped_orientation_benchmark import SEEDS,BY,TRANSFER_SCOPE,transfer_fit_rows,make_evidence
from .scoped_orientation_bank import OrientationBank
from . import scoped_orientation_codec as c

def build_bank(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    if len(pool)<304:raise RuntimeError("name inventory")
    names=np.random.default_rng(seed+71023).permutation(pool)[:304]
    ids=[core.encode_text(n)[0] for n in names]
    if len(set(ids))!=304:raise RuntimeError("source name alias")
    cursor=0
    def alloc(tag,n,k):
        nonlocal cursor
        x=names[cursor:cursor+n*k].reshape(n,k)
        cursor+=n*k
        return [(f"{tag}:{j}",tuple(row)) for j,row in enumerate(x)]
    fit_a,fit_b=alloc("by-fit",16,4),alloc("transfer-fit",16,4)
    an_a,an_b=alloc("by-anchor",4,2),alloc("transfer-anchor",4,2)
    ca_a,ca_b=alloc("by-cal",16,2),alloc("transfer-cal",16,2)
    alloc("by-held",24,2);alloc("transfer-held",24,2)
    assert cursor==304
    bank=OrientationBank()
    for scope,fit,anchor,cal in ((BY,fit_a,an_a,ca_a),(TRANSFER_SCOPE,fit_b,an_b,ca_b)):
        pair=fit_pair(pair_fit_rows(core,fit,mixed=False) if scope==BY else transfer_fit_rows(core,fit))
        anchors,_=make_evidence(core,anchor,scope,"anchor")
        calibration,_=make_evidence(core,cal,scope,"cal")
        bank=bank.with_context(scope,pair,anchors,calibration,expected_digest=bank.digest())
    return bank

def measure(bank,repeats):
    raw=bank.snapshot();pin=bank.digest();blob=c.encode(bank)
    restored=c.decode(blob,expected_digest=pin)
    if restored.snapshot()!=raw or restored.digest()!=pin:raise RuntimeError("lossless roundtrip failed")
    models={e.context:e.model.digest() for e in bank.entries}
    if {e.context:e.model.digest() for e in restored.entries}!=models:raise RuntimeError("model pin drift")
    data=json.loads(blob)["payload"]
    refs=sum(len(e["model"]["pair"]["support"])+sum(r["view"] is not None for r in e["anchors"]+e["calibration"]) for e in data["entries"])
    samples={}
    for name,fn in (("v2_snapshot",bank.snapshot),("v2_restore",lambda:OrientationBank.restore(raw,expected_digest=pin)),
                    ("compact_encode",lambda:c.encode(bank)),("compact_decode",lambda:c.decode(blob,expected_digest=pin))):
        ts=[]
        for _ in range(repeats):
            t=perf_counter_ns();fn();ts.append((perf_counter_ns()-t)/1e6)
        samples[name]={"median_ms":median(ts),"samples_ms":ts}
    a,b=len(raw.encode()),len(blob.encode())
    return {"v2_digest":pin,"model_pins":models,"v2_bytes":a,"compact_bytes":b,"saving_fraction":1-b/a,
            "unique_views":len(data["view_pool"]),"view_references":refs,"roundtrip_exact":True,"timings":samples}

def run(root,seeds,repeats=5):
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    torch.set_num_threads(1)
    for f,h in ro.ASSETS.items():
        if sha256((root/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    out={}
    for seed in seeds:
        core=Flat(root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            def enc_hash():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                             for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            before=clock();pins=enc_hash();updates=core.vsa_encoder.hashed_sdr.learn_updates
            r=measure(build_bank(core,seed),repeats);after=clock()
            if before!=after or pins!=enc_hash() or updates!=core.vsa_encoder.hashed_sdr.learn_updates:
                raise RuntimeError("physical/encoder state changed")
        finally:core.close()
        out[str(seed)]={**r,"clocks_before":before,"clocks_after":after,"encoder_pins":pins}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--repeats",type=int,default=5);a=p.parse_args()
    result={"scope":"actual_native_flat_BPE_input_only_optional_exact_storage_codec","assets":ro.ASSETS,
            "seeds":run(a.assets,a.seeds,a.repeats)}
    raw=json.dumps(result,indent=2,allow_nan=False)
    if a.out is None:print(raw)
    else:a.out.write_text(raw+"\n")
