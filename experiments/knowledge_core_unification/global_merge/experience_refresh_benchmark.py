"""Matched copy-on-write recurrent memory refresh, detached CPU only."""
import argparse,json
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import numpy as np
from .experience_core import ExperienceCore
from .test_experience_refresh import changes
from ..hkb.bound_world import HOME,world
from ..hkb.sealed_read import SealedMemory
from ..hkb.content_scalar import SearchGeometry
from ..hkb.content_bound import bounded_search
from ..hkb.joint import factual
from ..hkb.superposition import _probe

def elapsed(fn):
    t=perf_counter_ns();value=fn();return value,(perf_counter_ns()-t)/1e6

def run(seed,n,width):
    w=world(seed,n)
    c=ExperienceCore(w.body,"private-refresh",scope=HOME[0])
    k=(("sense",),width,9413);old_body=c._active()[1]
    m=c._read_memory(old_body,k)
    seal=SealedMemory(m);geo=SearchGeometry(seal)
    c._seals[k]=seal;c._geometry[k]=geo
    cold=ExperienceCore.restore(c.snapshot())
    who=m.pages[0].slots[0].key[5]
    cue=factual(old_body,_probe(m.pages[0].slots[0].key)).paired
    rows=[]
    for rev in (1,2,3):
        packets=changes(w,who,rev)
        def update(x):return x.revise(packets,expected_digest=x.digest())
        _,tw=elapsed(lambda:update(c))
        _,tc=elapsed(lambda:update(cold))
        assert c.snapshot()==cold.snapshot()
        b=c._active()[1];bc=cold._active()[1]
        tracker=c._trackers[k]
        tracked,tm=elapsed(tracker.refresh)
        c._trackers.pop(k);c._memory[k]=tracked.memory
        full,tf=elapsed(lambda:cold._read_memory(bc,k))
        assert tracked.memory.pages==full.pages and tracked.memory.generation==full.generation
        assert m.current()
        newseal,ts=elapsed(lambda:c._prior_seals.pop(k).reseal_copy(tracked.memory))
        newgeo,tg=elapsed(lambda:c._prior_geometry.pop(k).reseal_copy(newseal))
        directseal,tds=elapsed(lambda:SealedMemory(full))
        directgeo,tdg=elapsed(lambda:SearchGeometry(directseal))
        a=bounded_search(newseal,HOME,"sense","agent","patient",cue,geometry=newgeo,max_pages=128)
        d=bounded_search(directseal,HOME,"sense","agent","patient",cue,geometry=directgeo,max_pages=128)
        assert a==d
        c._seals[k]=newseal;c._geometry[k]=newgeo
        # The direct comparison always starts from the same current canonical
        # journal with cold derived state, so no cache asymmetry sneaks in.
        cold=ExperienceCore.restore(cold.snapshot())
        rows.append(dict(revision=rev,write_tracked_ms=tw,write_cold_ms=tc,refresh_ms=tm,
                         full_acquire_ms=tf,reseal_ms=ts,cold_seal_ms=tds,geometry_ms=tg,
                         cold_geometry_ms=tdg,mode=tracked.mode,reused=tracked.reused_pages,
                         pages=len(full.pages),seal_reused=newseal.allocation()["reused_geometry"],
                         scalar_reused=newgeo.reused,exact=True))
    return dict(seed=seed,n=n,width=width,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for n in (192,768):
        for width in (256,512):
            r=run(9749+n+width,n,width);rows.append(r);print(n,width,"PASS",flush=True)
    a.out.write_text(json.dumps(dict(rows=rows,numpy=np.__version__,native_activation=False),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
