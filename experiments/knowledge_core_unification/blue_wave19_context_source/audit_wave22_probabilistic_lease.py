import argparse,json
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture
from .wave22_uncertainty import partial,extract,metrics
from .wave22_fixed_theta import refit
from .context_reference_lease import compile as exact_compile,ALL
from .wave22_probabilistic_lease import compile,query
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_ca3_source_gate.gate import require
def audit(seed,rate):
    _,old,_,_=design(seed);M0,C,U0,H=source_fixture(seed+17000);require(M0.digest()==old.owner.digest(),'canonical M0 replica')
    ctx=seed%3;M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());n=partial(M1,old.locations[ctx][1],old.axes[2],rate,seed+89);h=partial(U1,old.locations[ctx][1],old.axes[2],rate,seed+89)
    new,ref=refit(old,M1,C);original=exact_compile(old,tuple(c[2]for c in C),seed)
    L0=compile(old,original,C);L1=compile(new,original,C);rows=[];held=[]
    for k in ALL:
        s,a,z=query(old,L0,k);t,b,w=query(new,L1,k)
        rows.append(dict(key=k,old_status=s,new_status=t,old_set=a,new_set=b,carrier_protected=bool(z is not None and w is not None and np.array_equal(z,w)),p0=old.posterior(k).tolist(),p1=None if not new.model.qualified[k[2]]else new.posterior(k).tolist()))
    for c in range(3):
        expected=extract(U1,H[c],new,'validate',c);by={tuple(r['key']):r for r in rows}
        covered=single=correct=refused=0
        for k,y,_ in expected:
            s=by[k]['new_set']
            if s is None:refused+=1;continue
            covered+=int(y in s);single+=int(len(s)==1);correct+=int(len(s)==1 and y in s)
        held.append(dict(context=c,n=len(expected),covered=covered,singleton=single,singleton_correct=correct,refused=refused))
    try:query(new,L0,ALL[0]);stale=False
    except ValueError:stale=True
    return dict(seed=seed,rate=rate,context=ctx,revised_packets=n,held_revised_packets=h,refit=ref,guard=L1.guard,protected_exact=sum(r['carrier_protected']for r in rows if r['key'][2]!=ctx),held=held,rows=rows,stale_refused=stale,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    # Specifically investigate the full-reselection failures, plus independent seed.
    for seed in (11407,11417,11459):
        for rate in (.2,.45,.7):
            try:r=audit(seed,rate)
            except Exception as e:r=dict(seed=seed,rate=rate,error=type(e).__name__+': '+str(e))
            rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,rate,r.get('protected_exact',r.get('error')),flush=True)
