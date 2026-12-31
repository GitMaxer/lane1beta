"""Fresh independently observed selective revisions, exact fast/slow local
state parity, correct guard refusal and witness locality, no native ticks."""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
from .fixture import design,source_fixture
from .wave22_uncertainty import extract,partial
from .wave22_fixed_theta import refit
from .wave23_selective_uncertainty import selective_revision
from .wave23_local_state import compile,query
from .wave23_local_state_fast import compile_fast,query_batch
from ..global_merge.experience_core import ExperienceCore
from .context_reference_lease import ALL
from ..blue_wave18_ca3_source_gate.gate import require
from collections import Counter

def audit(seed):
    _,initial,_,_=design(seed);M,C,U,H=source_fixture(seed+17000)
    require(M.digest()==initial.owner.digest(),'canonical original')
    old=ExperienceCore.restore(M.snapshot());oldU=ExperienceCore.restore(U.snapshot())
    partial(old,initial.locations[0][1],initial.axes[2],.45,seed+551);partial(oldU,initial.locations[0][1],initial.axes[2],.45,seed+551)
    s0,_=refit(initial,old,C)
    M1=ExperienceCore.restore(old.snapshot());U1=ExperienceCore.restore(oldU.snapshot())
    selective_revision(M1,initial.locations[1][1],initial.axes,seed+951);selective_revision(U1,initial.locations[1][1],initial.axes,seed+951)
    s1,_=refit(s0,M1,C)
    M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot())
    for _ in range(2):
        selective_revision(M2,initial.locations[1][1],initial.axes,seed+951);selective_revision(U2,initial.locations[1][1],initial.axes,seed+951)
    s2,_=refit(s1,M2,C)
    result=dict(seed=seed,policies={},native_ticks=0)
    for policy in ('fit_threshold','fit_cal_corroborated'):
        leases=[];stages=[]
        for s,Ux in ((s0,oldU),(s1,U1),(s2,U2)):
            t=time.perf_counter();slow=compile(s,C,policy=policy);slow_compile=time.perf_counter()-t
            t=time.perf_counter();fast=compile_fast(s,C,policy=policy);fast_compile=time.perf_counter()-t
            require(slow.digest()==fast.digest(),'fast and direct complete lease exact parity')
            t=time.perf_counter();q=tuple((k,*query(s,slow,k))for k in ALL);slow_read=time.perf_counter()-t
            t=time.perf_counter();b=query_batch(s,fast);fast_read=time.perf_counter()-t
            require(q==b,'fast and direct all epistemic states exact')
            truth={};distributions={}
            for c,h in enumerate(H):
                cc=Counter((k,z)for k,z,_ in extract(Ux,h,s,'validate',c))
                for k in ALL:
                    if k[2]!=c:continue
                    n=tuple(cc[k,j]for j in range(3));require(sum(n)>=6,'independent held support');truth[k]=n.index(max(n))if max(n)/sum(n)>=.8 else 3;distributions[k]=n
            stages.append(dict(pin=fast.digest(),slow_compile_s=slow_compile,fast_compile_s=fast_compile,slow_read_s=slow_read,fast_read_s=fast_read,guards=fast.guards,rows=[dict(key=k,status=status,state=state,truth=truth[k],held_distribution=distributions[k])for k,status,state in b]))
            leases.append(fast)
        a,b,c=[{r[0]:r for r in L.rows}for L in leases];protected=[k for k in a if k[2]!=1 or k[0]==2]
        require(all(a[k]==b[k]for k in protected),'unaffected tuple witness, posterior and state exact')
        require(all(a[k][1:5]==c[k][1:5]for k in a),'semantic M2 restoration')
        negatives=[]
        for s,L in ((s1,leases[0]),(s0,replace(leases[0],threshold=.79)),(s0,replace(leases[0],rows=leases[0].rows[::-1]))):
            try:query_batch(s,L);negatives.append(False)
            except ValueError:negatives.append(True)
        require(all(negatives),'stale and forged authority refused')
        result['policies'][policy]=dict(stages=stages,protected_exact=len(protected),restored_semantic=len(a),negative_refused=sum(negatives))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in a.seeds:
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0)
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,'pass'if 'policies'in r else r['error'],flush=True)
