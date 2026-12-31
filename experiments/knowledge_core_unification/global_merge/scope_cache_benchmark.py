"""Lossless derived pin caching over actual native input scope memory."""
import argparse,json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge,ScopeCheck,VERSION,_dump,_sha
from ..hmce.vsa2_projector.scope_contrast import ContrastPair,span
from ..hmce.vsa2_projector.scope_contrast_probe import PAIRS
from ..hmce.vsa2_projector.scope_microfield_probe import BY,TR,T
from ..hmce.vsa2_projector.scoped_orientation_benchmark import observations
from ..hmce.vsa2_projector import role_orientation as ro

def legacy(k):
    p=dict(version=VERSION,pairs=[asdict(x) for x in k.pairs],checks=[[asdict(c),a] for c,a in k.checks])
    blob=_dump(dict(payload=p,sha256=_sha(p)))
    return blob,sha256(blob.encode()).hexdigest()

def run(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    pool=np.random.default_rng(seed+74823).permutation(pool);i=0
    def obs(phrase):
        nonlocal i
        a,b=pool[i:i+2];i+=2
        v,spans,p=observations(core,f"{a} {phrase} {b} yesterday.")
        return span(v,spans),p
    k=ScopeKnowledge()
    for scope in (BY,TR):
        pairs=[];checks=[]
        for j,(pos,neg) in enumerate(PAIRS[scope]):
            for rep in range(2):
                x,p=obs(pos);y,q=obs(neg)
                pairs.append(ContrastPair(f"{scope}-{j}-{rep}",scope,p,q,x,y))
        for expected,rows in ((scope,T["held"][scope][:3]),(None,T["hard_unknown"][None][:2] if scope==BY else T["hard_unknown"][None][6:8])):
            for j,phrase in enumerate(rows):
                x,p=obs(phrase);checks.append(ScopeCheck(f"{scope}-{expected}-{j}",p,expected,x))
        k,_=k.extend(pairs,checks,expected_digest=k.digest())
    blob,pin=legacy(k)
    assert (blob,pin)==(k.snapshot(),k.digest())
    old=[];new=[]
    for j in range(100):
        t=perf_counter_ns();a=legacy(k);old.append((perf_counter_ns()-t)/1e6)
        t=perf_counter_ns();b=(k.snapshot(),k.digest());new.append((perf_counter_ns()-t)/1e6)
        assert a==b
    restored=ScopeKnowledge.restore(blob,expected_digest=pin)
    assert (restored.snapshot(),restored.digest())==(blob,pin)
    return dict(seed=seed,names=i,journal_bytes=len(blob.encode()),repeats=100,
                serialize_and_pin_ms_p50=median(old),cached_ms_p50=median(new),exact=True)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=[]
    for f,h in ro.ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    for seed in (10067,10069,10079):
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=run(core,seed);assert int(core.chemistry.tick)==int(core.moe_cortex.global_clock_tick)==0
            out.append(r);print(r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="exact_cached_canonical_scope_journal_pin",rows=out,assets=ro.ASSETS),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
