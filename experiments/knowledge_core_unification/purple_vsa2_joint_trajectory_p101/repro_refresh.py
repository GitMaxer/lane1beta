"""Run unchanged against Wave14 or the Purple fix. Corruption is local synthetic state."""
import json
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import world, report, calibration, HOME, PATHS, target
from ..hkb.contract import LABELS
from ..hkb.lattice import Field
from ..hkb.superposition import Memory, Page, values
from ..hkb.trajectory import freeze, travel


def run():
    rows=[]
    for seed in (9689,9697,9701):
        for width,n in ((256,24),(512,48)):
            w=world(seed,n)
            m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
            p=m.pages[0]; slot=p.slots[0]; who=slot.key[-2]
            original=p.unbind(m.seed)[slot.key]
            changed=Field(tuple((i,level,tuple(np.roll(v,1))) for i,level,v in original.rows))
            bad=Page(p.slots,(p.vector+slot.columns(width,seed)@(
                values(changed)-values(original))).astype("<f8").tobytes())
            corrupt=replace(m,pages=(bad,*m.pages[1:]))
            assert not corrupt.content_current()
            before=corrupt.recover(slot.key)[0]
            other=m.pages[-1].slots[-1].key[-2]
            w.body.write(report("obs-"+other,"red",other,w.states[other],1),expected_prior=0)
            try:
                fresh=corrupt.refresh()
            except ValueError as exc:
                rows.append(dict(seed=seed,width=width,before=before,refresh="refused",reason=str(exc)))
                continue
            status,field=fresh.recover(slot.key)
            cal,maps,_=calibration(seed)
            program=freeze(cal,HOME,("a","b"))
            out=travel(fresh,program,w.queries[who],PATHS[0])
            expected=target(w.states[who],PATHS[0],maps)
            err=max(float(np.max(np.abs(np.asarray(v)-expected[LABELS.index(k)])))
                    for k,v in out.inferred) if out.inferred else None
            rows.append(dict(seed=seed,width=width,before=before,refresh="accepted",
                fresh_content_current=fresh.content_current(),fresh_recover=status,
                altered_page_reused=any(x is bad for x in fresh.pages),
                recovered_max_error=float(np.max(np.abs(values(field)-values(original)))) if field else None,
                factual_status=out.facts.evidence.status,trajectory_status=out.status,
                trajectory_max_error=err))
    return rows

if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
