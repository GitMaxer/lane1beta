import argparse,json,time
from pathlib import Path
from dataclasses import replace
from .fixture import design,source_fixture
from .wave22_fixed_theta import read as plain
from .wave22_cached_read import read
from .wave21_revision import revise_context
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_ca3_source_gate.gate import require

def audit(seed):
    _,s,_,_=design(seed);M,C,_,_=source_fixture(seed+17000);require(s.owner.digest()==M.digest(),'canonical M0 replica')
    res=[]
    # Cold/warm generation and two real revisions are measured separately.
    for i in range(3):
        if i:revise_context(M,s.locations[seed%3][1],s.axes[2])
        t=time.perf_counter();a=plain(M,C);plain_s=time.perf_counter()-t
        t=time.perf_counter();b=read(M,C);first_s=time.perf_counter()-t
        t=time.perf_counter();c=read(M,C);warm_s=time.perf_counter()-t
        require(a==b==c,'exact full immutable source observations')
        res.append(dict(generation=i,observations=sum(len(p)for c in a[0]for p in c),source_pin=a[2],plain_seconds=plain_s,first_seconds=first_s,warm_seconds=warm_s))
    # Tamper solely in this disposable owner's derived cache, never journal.
    _,body,_,_,_=M._active();sid=next(iter(body._active));pin,r=body._active[sid];bad=replace(r,context='tampered')
    body._active[sid]=(pin,bad)
    try:
        try:read(M,C);refused=False
        except ValueError:refused=True
    finally:body._active[sid]=(pin,r)
    require(refused and read(M,C)==plain(M,C),'corrupt derived row refusal and exact recovery')
    return dict(seed=seed,rows=res,derived_tamper_refused=refused,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11461,11467,11471):
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e))
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,r.get('derived_tamper_refused',r.get('error')),flush=True)
