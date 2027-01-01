"""Small independent synthetic HKB-shaped fixture; source provenance is simulated."""
import sys
from hashlib import sha256
import json
import time
import numpy as np
from .carrier import Snapshot, equivalent, value_at, TOL

def fixture(seed,entropy=False):
    rng=np.random.default_rng(seed)
    shape=(4,6,8,4)
    keys=list(np.ndindex(shape[:-1]))
    a=rng.integers(1,7,size=4)
    b=rng.integers(1,7,size=6)
    c=rng.integers(1,7,size=8)
    records={}
    # Dense structured observed distribution; one context block omitted, no inference admission.
    for i,j,k in keys:
        if i==3 or (i==2 and j==5): continue
        if entropy=="interaction":
            # Genuine multiplicative 3-way variation, non-additive source family.
            t=int(a[i])*int(b[j])*int(c[k])/1000
            w=(.2+t,.3-t/2,.5-t/2); level=17
        elif entropy:
            w=rng.dirichlet(np.ones(3)); level=int(rng.integers(64))
        else:
            t=(int(a[i])+int(b[j])+int(c[k]))/100
            w=(.2+t,.3-t/2,.5-t/2); level=round(4+int(a[i])+int(b[j])+int(c[k]))
        records[i,j,k]=(sha256(f"receipt-{seed}-{i}-{j}-{k}".encode()).hexdigest(),(*map(float,w),level/63))
    return shape,records

def run(seed,entropy=False):
    shape,records=fixture(seed,entropy)
    start=time.perf_counter(); m=Snapshot.build(shape,records,rank_cap=4,byte_cap=4096); build=time.perf_counter()-start
    result={"seed":seed,"entropy":entropy,"records":len(records),"tt_admitted":m is not None,"tt_build_ms":build*1e3,
            "flat_payload":len(records)*32}
    if m is None: return result
    assert m.valid()
    def accuracy(snapshot,current):
        return sum(snapshot.read(k,p,snapshot.epoch)[0]=="observed" and equivalent(snapshot.read(k,p,snapshot.epoch)[1],v)
                   for k,(p,v) in current.items())
    start=time.perf_counter(); count=accuracy(m,records); ms=(time.perf_counter()-start)*1e3
    keys=list(records); existing=keys[0]; deleted=keys[1]; added=(3,0,0)
    changed=(.25,.25,.5,20/63)
    m2=m.update(existing,"corrected",changed,old_pin=records[existing][0],current_epoch=0,next_epoch=1)
    m3=m2.update(deleted,"retracted",None,old_pin=records[deleted][0],current_epoch=1,next_epoch=2)
    m4=m3.update(added,"acquired",changed,old_pin=None,current_epoch=2,next_epoch=3)
    current=dict(records); current[existing]=("corrected",changed); del current[deleted]; current[added]=("acquired",changed)
    preserved={k:v for k,v in current.items() if k not in (existing,added)}
    unknown=[k for k in np.ndindex(shape[:-1]) if k not in records]
    result.update(tt_sizes=m.sizes(),tt_ranks=[c.shape[2] for c in m.cores],rrms_bound=m.error_bound,
                  exact_reads=count,tt_guarded_read_ms=ms,unknown_refusal=sum(m.read(k,"invented",0)[0]=="unknown" for k in unknown),
                  unknown_count=len(unknown),post_update_correct=accuracy(m4,current),protected_correct=accuracy(m4,preserved),
                  protected_total=len(preserved),revoke=m4.read(deleted,"retracted",3)[0],
                  stale=m.read(existing,records[existing][0],3)[0],wrong_pin=m4.read(existing,"old",3)[0],
                  core_identity=all(a is b for a,b in zip(m.cores,m4.cores)),
                  post_update_sizes=m4.sizes())
    # Strong exact-flat baseline: same directory/receipt semantics; runtime direct array values.
    start=time.perf_counter()
    flat_reads=sum(records[k][0]==p and equivalent(records[k][1],v) for k,(p,v) in records.items())
    result["flat_reads"]=flat_reads; result["flat_read_ms"]=(time.perf_counter()-start)*1000
    return result

if __name__=="__main__":
    print(json.dumps([run(seed,entropy) for seed in (260101,260103,260107,260109) for entropy in (False,"interaction",True)],indent=2))
