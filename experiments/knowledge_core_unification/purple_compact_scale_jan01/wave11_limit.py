"""Independent prior Wave11 domain cap probe, no runtime modifications."""
from pathlib import Path
from time import perf_counter
import json,sys
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from .benchmark import ScaleArm,check

def main():
    out=[];path=Path(__file__).with_name('wave11_limit_results.json')
    for seed,n,regime in ((22591,128,'dense'),(22593,256,'mixed'),(22597,512,'skew')):
        t=perf_counter();print(seed,'start',flush=True)
        try:a=ScaleArm('wave11',seed,n,regime)
        except ValueError as exc:r=dict(seed=seed,n=n,regime=regime,admitted=False,error=str(exc),elapsed_s=perf_counter()-t)
        else:
            keys=tuple(key(w,a.places[w])for w in a.states);truth={k:factual(a.body,_probe(k)).paired for k in keys};pos=neg=0
            for i in range(0,len(keys),32):p,q=check(keys[i:i+32],a.gate.issued.read_batch(keys[i:i+32]),truth);pos+=p;neg+=q
            r=dict(seed=seed,n=n,regime=regime,admitted=True,build_ms=a.build_ms,elapsed_s=perf_counter()-t,positive=pos,negative=neg,layout=a.layout(),stats=dict(a.gate.issued.memory.stats))
        out.append(r);path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(r,flush=True)
if __name__=='__main__':main()
