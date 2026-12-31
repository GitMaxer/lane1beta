import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import sample,act
from .test_prefix import fixture
from .recurrence import Program
from .prefix import PrefixProgram
SEEDS=(10139,10141,10151)


def timing(f,n=5):
    out=[]
    for _ in range(n):
        start=time.perf_counter_ns();f();out.append((time.perf_counter_ns()-start)/1e6)
    return statistics.median(out)


def run():
    rows=[]
    for seed in SEEDS:
        for width in (256,512):
            for noise in (0.,.01):
                rng,u,m,truth=fixture(seed,width,noise)
                for n in (1,2,8,32,64):
                    roles=tuple('AB'[i%2] for i in range(n));a=Program.compile(m,'context',roles);b=PrefixProgram.compile(m,'context',roles)
                    qs=[sample(rng,u) for _ in range(24)]
                    ref=[m.compose(x,'context',roles) for x in qs];prefix=[b.run(x,trace=True) for x in qs];increment=[a.run(x,trace=True) for x in qs]
                    maxdelta=0.;accepted=0;truth_error=[];correct=wrong=0;max_steps=0;fallback=0
                    for x,rr,pp,aa in zip(qs,ref,prefix,increment,strict=True):
                        assert [i.status for i in rr]==[i.status for i in pp.steps]==[i.status for i in aa.steps]
                        assert [i.memory_pin for i in rr]==[i.memory_pin for i in pp.steps]==[i.memory_pin for i in aa.steps]
                        max_steps=max(max_steps,len(rr));fallback+=int(pp.mode!='prefix')
                        for ri,pi,ai in zip(rr,pp.trace,aa.trace,strict=True):
                            if ri.vector is None:assert pi is None and ai is None
                            else:maxdelta=max(maxdelta,float(np.max(np.abs(ri.vector-pi))),float(np.max(np.abs(ri.vector-ai))))
                        if rr[-1].vector is not None:
                            accepted+=1;y=x
                            for role in roles:y=act(y,u,truth[role])
                            e=float(np.sum((pp.vector-y)**2)/max(np.sum((y-x)**2),1e-12));truth_error.append(e)
                            threshold=1e-6 if not noise else 1e-3
                            correct+=e<threshold;wrong+=e>=threshold
                    assert maxdelta<1e-10
                    stock=lambda:[m.compose(x,'context',roles) for x in qs]
                    def final_only(x):
                        for i,role in enumerate(roles):
                            r=m.read(x,'context',role,cue_origin='observed' if i==0 else 'inferred')
                            if r.vector is None:break
                            x=r.vector
                        return r
                    stock_final=lambda:[final_only(x) for x in qs]
                    loop=lambda:[a.run(x) for x in qs]
                    fast=lambda:[b.run(x) for x in qs]
                    row=dict(seed=seed,width=width,noise=noise,length=n,queries=len(qs),accepted=accepted,refused=len(qs)-accepted,
                        truth_correct=int(correct),truth_wrong=int(wrong),truth_mean=float(np.mean(truth_error)) if truth_error else None,
                        max_delta=maxdelta,max_steps=max_steps,fallback=fallback,stock_ms=timing(stock),stock_final_ms=timing(stock_final),loop_ms=timing(loop),prefix_ms=timing(fast),
                        compile_ms=timing(lambda:PrefixProgram.compile(m,'context',roles),3),prefix_numeric_bytes=b.nbytes())
                    rows.append(row)
                    print(seed,width,noise,n,accepted,fallback,round(row['stock_ms'],2),round(row['prefix_ms'],2),flush=True)
    return dict(scope='actual learned Wave15A residual programs, held synthetic states; exact status and numerical recurrence parity not native or natural language',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
