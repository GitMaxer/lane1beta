"""Fresh (not unit-test) seeds; reference direct branch travel vs batched transport."""
import json
from time import perf_counter_ns
from statistics import median
from unittest.mock import patch
from collections import Counter

import numpy as np

from ..hkb.alternatives import _parse
from ..hkb.bound_world import PATHS
from ..hkb.joint import joint_read
from ..hkb.superposition import Memory
from .joint_trajectory import read, _batch, _reference
from .test_joint_trajectory import setup, alt, P, Q

SEEDS=(9653,9661,9677)


def compare(x,y):
    assert (x.status,x.atlas,x.memory,x.theta,x.path,x.navigation) == (
        y.status,y.atlas,y.memory,y.theta,y.path,y.navigation)
    err=0.
    for a,b in zip(x.branches,y.branches,strict=True):
        assert (a.identity,a.mass,a.dependence,a.status,a.failed_step)==(
            b.identity,b.mass,b.dependence,b.status,b.failed_step)
        for (k,v),(l,w) in zip(a.components,b.components,strict=True):
            assert k==l
            err=max(err,float(np.max(np.abs(np.asarray(v)-w))))
    for (k,v),(l,w) in zip(x.marginals,y.marginals,strict=True):
        assert k==l
        err=max(err,float(np.max(np.abs(np.asarray(v)-w))))
    assert err <= 1e-10
    return err


def main():
    report={"seeds":SEEDS,"widths":{}}
    for width in (256,512):
        totals=Counter()
        errors=[]
        full_ms=[[],[]]
        core_ms=[[],[]]
        for seed in SEEDS:
            w,a,v,m,p,_=setup(seed,width)
            rng=np.random.default_rng(seed+100000)
            q=w.queries["held-0"]
            panels=[]
            for j in range(64):
                x=rng.dirichlet(np.ones(2),size=(2,2))
                pairs=[tuple(tuple(z)+(0.,) for z in pair) for pair in x]
                if j%8==0:
                    pairs[1]=( (0.,0.,1.), Q )
                masses=rng.dirichlet(np.ones(2))
                # Both methods get identical, answer-free branches.
                sample=(alt(q,pairs,masses=masses),PATHS[j%len(PATHS)])
                panels.append(sample)
            for raw,path in panels:
                # Alternate execution order to reduce directional timing bias.
                out=[None,None]
                order=(int(rng.integers(2)),)
                for k in (order[0],1-order[0]):
                    t=perf_counter_ns()
                    out[k]=read(m,p,raw,a,v,path,batched=bool(k))
                    full_ms[k].append((perf_counter_ns()-t)/1e6)
                errors.append(compare(*out))
                totals[out[1].status]+=1
                choices=_parse(raw)
                facts=joint_read(m.owner,raw).facts
                order=(int(rng.integers(2)),)
                for k in (order[0],1-order[0]):
                    runner=(_reference,_batch)[k]
                    t=perf_counter_ns()
                    runner(m,p,path,choices,facts)
                    core_ms[k].append((perf_counter_ns()-t)/1e6)
            raw,path=panels[1]
            original=Memory.recover
            count=[0,0]
            for k,runner in enumerate((_reference,_batch)):
                with patch.object(Memory,"recover",autospec=True,
                                  side_effect=lambda self,key: original(self,key)) as rec:
                    runner(m,p,path,_parse(raw),joint_read(m.owner,raw).facts)
                    count[k]=rec.call_count
            assert count==[2,1],count
            totals["reference_page_recovers"]+=count[0]
            totals["batch_page_recovers"]+=count[1]
        report["widths"][str(width)]={"status_counts":dict(totals),"max_abs_error":max(errors),
            "full_median_ms_reference_batch":[median(x) for x in full_ms],
            "transport_median_ms_reference_batch":[median(x) for x in core_ms]}
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
