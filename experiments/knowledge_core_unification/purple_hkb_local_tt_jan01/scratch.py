"""Fresh actual-source correction scratch and retained protected-root cost."""
import json,tracemalloc
from time import perf_counter
import numpy as np
from ..purple_hkb_deep_law_jan01.models import select
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .fixture import world,revisions
from .bench import batch
from .patch import infer_block,retention_proof,slice_fit,cal_gate
def measure(fn):
    tracemalloc.start();start=perf_counter();r=fn();ms=(perf_counter()-start)*1000;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return r,dict(ms=ms,trace_peak=peak)
def run(seed=274221):
    w=world(seed,"slice");PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration)
    _,_,chosen,_t,_c=train(g.tape,seed,features=(8,));old=chosen[8];prior=g.tape.roots[0];initial,_=g.tape.arrays(8)
    batch(g,revisions(w,w.fit+w.cal,"slice",1,0));data,_=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    block,_=infer_block(*initial["fit"],fx,fy)
    (_proof,protected),proof_metric=measure(lambda:retention_proof(g.tape,old,block,prior))
    seen=set();common=heap(g,seen);root_extra=heap(prior,seen);old_law_extra=heap(old,seen)
    input_bytes=sum(x.nbytes+y.nbytes for d in (initial,data)for x,y in d.values())
    (spec,full),fullmetric=measure(lambda:select("tt",fx,fy,cx,cy,seed,warm=old.spec))
    inside=block.mask(fx);local_x=fx[inside];local_y=fy[inside]
    support=bytes(sum(1<<int(v)for v in np.unique(local_x[:,i]))for i in range(local_x.shape[1]))
    def local():
        work=0;candidates=[]
        for axis in range(local_x.shape[1]):
            s,c=slice_fit(old.spec,block,local_x,local_y,axis,support);work+=c
            candidates.append((s,cal_gate(s,old.spec,block,cx,cy)))
        return work,candidates
    (work,candidates),localmetric=measure(local)
    assert any(v["admitted"]for s,v in candidates)
    return dict(seed=seed,protected=protected,proof=proof_metric,common_gate_heap=common,prior_root_extra_heap=root_extra,
                old_law_extra_heap=old_law_extra,old_new_fit_cal_array_bytes=input_bytes,
                full_warm=dict(metric=fullmetric,work=full["work"],cal_mae=full["cal_mae"]),
                local=dict(metric=localmetric,work=work,admitted_axes=sum(v["admitted"]for s,v in candidates)))
if __name__=="__main__":print(json.dumps(run(),indent=2))
