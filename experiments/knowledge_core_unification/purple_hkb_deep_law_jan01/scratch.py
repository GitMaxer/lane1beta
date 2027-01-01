"""Fresh actual-source fit/cal training allocation panel, no held reads."""
import json,tracemalloc
from .histories import World,collect,INITIAL
from .models import select
from ..hkb.body import _receipt
from .law import train
if __name__=="__main__":
    w=World(272211)
    w.install(w.calibration,w.fit[:INITIAL],(0,1,2),"fit");w.install(w.calibration,w.cal,(0,1,2),"cal")
    before,_,_=collect(w.calibration);fx,fy=before[8]["fit"];cx,cy=before[8]["validate"]
    warm,initial=select("tt",fx,fy,cx,cy,w.seed+8)
    w.extend();data,proof,meta=collect(w.calibration)
    data={8:data[8]}
    laws,reports,chosen,common,tentative=train(w.calibration,data,proof,meta,w.seed,trace=True)
    fx,fy=data[8]["fit"];cx,cy=data[8]["validate"]
    tracemalloc.start();_,incremental=select("tt",fx,fy,cx,cy,w.seed+8,warm=warm)
    incremental["trace_peak"]=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    # Actual source revocation: one fit target loses independent support.
    sid=w.fit[7].tag+"-event-2.fit-red";old=chosen.get(8)
    w.calibration.revoke(_receipt(w.calibration._active[sid][0]))
    assert old is not None and not old.current()
    revised,reproof,remeta=collect(w.calibration)
    fx,fy=revised[8]["fit"];cx,cy=revised[8]["validate"]
    _,cold_revoke=select("tt",fx,fy,cx,cy,w.seed+8)
    _,warm_revoke=select("tt",fx,fy,cx,cy,w.seed+8,warm=old.spec)
    print(json.dumps(dict(seed=w.seed,metadata=meta,common_authority_heap=common,initial=initial,warm_tt=incremental,revocation=dict(metadata=remeta,proof_changed=reproof!=proof,cold=cold_revoke,warm=warm_revoke),
                          input_bytes=sum(x.nbytes+y.nbytes for x,y in data[8].values()),
                          reports={k[1]:v for k,v in reports.items()},chosen={str(f):l.spec.family for f,l in chosen.items()}),indent=2))
