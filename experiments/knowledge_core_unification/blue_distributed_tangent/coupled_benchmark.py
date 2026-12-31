"""Source-disjoint HKB training, unseen continuous mixtures and whole paths.
Controls: identical information flat sparse, unconstrained dense linear model,
best single-source, shuffled-target whole pipeline null, reversed path.
All held results are synthetic, no native or GPU.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,PATHS,FACETS,record
from ..hkb.contract import LABELS
from .coupled_world import calibration,held,truth,apply as generator
from .coupled import freeze,read,_T2,_CENTER,_P
from .memory import TangentMemory

SEEDS=(9671,9677,9683,9689,9697)
def flat(state,op):
    return {c.target:sum(t.weight*(_P[t.permutation]@state[t.source]) for t in c.terms) for c in op.outputs}
def dense_fit(data):
    def vector(state):return np.concatenate([np.asarray(state[i])@_T2 for i in FACETS])
    learned={}
    for op,parts in data.items():
        x=np.stack([vector(a) for a,b in parts["fit"]]);y=np.stack([vector(b) for a,b in parts["fit"]])
        learned[op]=np.linalg.lstsq(x,y,rcond=1e-12)[0]
    return learned,vector
def dense_predict(state,path,dense,vector):
    x=vector(state)
    for op in path:x=x@dense[op]
    return {i:x[2*j:2*j+2]@_T2.T+_CENTER[:3] for j,i in enumerate(FACETS)}
def error(a,b):
    if set(a)!=set(b):return None
    return max(float(np.max(np.abs(np.asarray(a[i])-b[i]))) for i in a)
def bench(seed):
    t=time.perf_counter_ns();cal,maps,data=calibration(seed);witness_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();p=freeze(cal,HOME,("a","b"));learn_ms=(time.perf_counter_ns()-t)/1e6
    single=freeze(cal,HOME,("a","b"),max_terms=1)
    shams=[freeze(cal,HOME,("a","b"),shuffle_seed=seed+j+50000) for j in range(8)]
    learned={o.name:o for o in p.operators};one={o.name:o for o in single.operators}
    dense,vec=dense_fit(data)
    assert all(o.qualified for o in p.operators)
    b,states,queries=held(seed,32)
    rows=[]
    for width in (256,512):
        mem=TangentMemory.acquire(b,("sense",),width=width,seed=seed)
        counts={k:0 for k in ("distributed_correct","flat_correct","dense_correct","single_ungated_correct","wrong_order_correct","wrong_order_total","refused")}
        errors={k:0. for k in ("coupled","flat","dense","single")}
        times={k:[] for k in ("coupled_full_read","flat_operator_only","dense_operator_only")}
        for who,q in queries.items():
            state=states[who]
            for path in PATHS:
                expected=truth(state,maps,path)
                t=time.perf_counter_ns();status,fact,pred=read(mem,p,q,path);times["coupled_full_read"].append((time.perf_counter_ns()-t)/1e6)
                if status!="inferred":
                    counts["refused"]+=1;continue
                e=error({LABELS.index(k):v for k,v in pred},expected);assert e is not None
                counts["distributed_correct"]+=int(e<1e-10);errors["coupled"]=max(errors["coupled"],e)
                t=time.perf_counter_ns();f=state
                for op in path:f=flat(f,learned[op])
                times["flat_operator_only"].append((time.perf_counter_ns()-t)/1e6)
                e=error(f,expected);counts["flat_correct"]+=int(e<1e-10);errors["flat"]=max(errors["flat"],e)
                t=time.perf_counter_ns();d=dense_predict(state,path,dense,vec)
                times["dense_operator_only"].append((time.perf_counter_ns()-t)/1e6)
                e=error(d,expected);counts["dense_correct"]+=int(e<1e-10);errors["dense"]=max(errors["dense"],e)
                f=state
                for op in path:f=flat(f,one[op])
                e=error(f,expected);counts["single_ungated_correct"]+=int(e<1e-10);errors["single"]=max(errors["single"],e)
                if path!=tuple(reversed(path)):
                    counts["wrong_order_total"]+=1
                    status2,_,wrong=read(mem,p,q,tuple(reversed(path)))
                    e=error({LABELS.index(k):v for k,v in wrong},expected) if status2=="inferred" else None
                    counts["wrong_order_correct"]+=int(e is not None and e<1e-10)
        before={who:read(mem,p,q,PATHS[0])[2] for who,q in queries.items()}
        prior=mem;theta=p.digest;changed={i:tuple(np.roll(v,1)) for i,v in states["held-0"].items()}
        # Each width uses a fresh owner clone before intervention to avoid exposure.
        from ..hkb.body import KnowledgeBody
        fresh=KnowledgeBody.loads(b.dumps());mem=TangentMemory.acquire(fresh,("sense",),width=width,seed=seed)
        record(fresh,"obs-held-0","held-0",changed,1)
        stale=read(mem,p,queries["held-0"],PATHS[0])[0]
        new=mem.refresh()
        s,_,v=read(new,p,queries["held-0"],PATHS[0]);e=error({LABELS.index(k):v for k,v in v},truth(changed,maps,PATHS[0]))
        protected=sum(error({LABELS.index(k):v for k,v in read(new,p,q,PATHS[0])[2]},
                            {LABELS.index(k):v for k,v in before[who]})<1e-10 for who,q in queries.items() if who!="held-0")
        rows.append(dict(width=width,counts=counts,errors=errors,protected=protected,protected_total=len(queries)-1,
                         changed_error=e,changed_status=s,theta_unchanged=p.digest==theta,stale=stale,
                         memory_changed=new.generation!=mem.generation,
                         timings={k:dict(median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95))) for k,v in times.items()}))
    # Count model values only, plus actual serialized budget including proof/groups.
    # An equal-information flat implementation of same sparse terms would have same model bytes.
    return dict(seed=seed,fit_events=sum(x.fit_count for x in p.operators),cal_events=sum(x.cal_count for x in p.operators),
                coupled_outputs=sum(len(o.outputs) for o in p.operators),
                pair_terms=sum(len(c.terms) for o in p.operators for c in o.outputs),
                qualified=sum(c.qualified for o in p.operators for c in o.outputs),
                single_qualified=sum(c.qualified for o in single.operators for c in o.outputs),
                shuffle_any_operator_qualified=sum(any(o.qualified for o in z.operators) for z in shams),
                shuffle_any_output_qualified=sum(any(c.qualified for o in z.operators for c in o.outputs) for z in shams),
                shuffle_trials=len(shams),parameter_payload_proxy=sum(1+len(c.terms)*(1+1+8) for o in p.operators for c in o.outputs),
                actual_program_bytes=len(p.packed()),dense_numeric_bytes=sum(x.nbytes for x in dense.values()),
                witness_ms=witness_ms,fit_ms=learn_ms,rows=rows)
def main(path):
    out=[]
    for seed in SEEDS:
        r=bench(seed);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        print(seed,r["qualified"],r["single_qualified"],r["shuffle_any_output_qualified"],[(x["width"],x["counts"]) for x in r["rows"]],flush=True)
if __name__=="__main__":main(sys.argv[1])
