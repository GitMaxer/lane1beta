"""Actual HKB source-level counterexamples; no external input or native ticks."""
from dataclasses import replace
import json
import numpy as np
from ..hkb.bound_world import world,calibration,HOME,PATHS,target
from ..hkb.contract import Query,LABELS
from ..hkb.superposition import Memory,address
from ..hkb.readplan import ReadPlan
from ..hkb.trajectory import freeze,travel


def setup(seed,width):
    w=world(seed,4);cal,maps,_=calibration(seed)
    m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
    program=freeze(cal,HOME,("a","b"))
    q=w.queries["held-0"];key=address(Query.parse(q))
    plan=ReadPlan.compile(m,key)
    return w,m,program,maps,q,key,plan


def alter_plan(plan,width):
    dual=np.frombuffer(plan.dual,"<f8").reshape(-1,width).copy()
    dual[:3]=np.roll(dual[:3],1,axis=0)
    return replace(plan,dual=dual.astype("<f8").tobytes())


def alter_program(program):
    law=program.laws[0]
    dest=tuple(v for k in range(0,len(law.destination),3)
               for v in np.roll(law.destination[k:k+3],1))
    # same size, bijective complete triads, but changed transfer law
    law=replace(law,destination=tuple(map(int,dest)))
    return replace(program,laws=(law,*program.laws[1:]))


def report():
    rows=[]
    for seed in (9767,9773,9781):
        for width in (256,512):
            w,m,p,maps,q,key,plan=setup(seed,width)
            expected=target(w.states["held-0"],PATHS[0],maps)
            good=travel(m,p,q,PATHS[0],plan=plan)
            assert good.status=="inferred"
            for name,pg,pl in (("read_plan",p,alter_plan(plan,width)),
                               ("theta",alter_program(p),plan)):
                r=travel(m,pg,q,PATHS[0],plan=pl)
                e=(max(float(np.max(np.abs(np.asarray(v)-expected[LABELS.index(k)])))
                      for k,v in r.inferred) if r.inferred else None)
                rows.append(dict(seed=seed,width=width,altered=name,
                    program_current=pg.current(),reported_theta_same=r.theta==good.theta,
                    memory_current=m.content_current(),fact_status=r.facts.evidence.status,
                    outcome=r.status,max_error=e))
    return rows

if __name__=="__main__":
    print(json.dumps(report(),indent=2,sort_keys=True))
