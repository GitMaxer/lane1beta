"""Evolving epistemic memory M: simultaneous resolution and new conflict in
the same context, unchanged forward groups remain exact. Actual canonical
source revisions and independent held observers; unchanged topology theta.
No native W, no text answer or external token selection."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .fixture import design,source_fixture
from .wave22_fixed_theta import refit
from .wave22_uncertainty import extract
from .wave23_local_state_fast import compile_fast,query_batch
from .wave23_direct_tuple import compile as direct_compile,query_batch as direct_query
from .context_reference_lease import ALL
from ..global_merge.experience_core import ExperienceCore
from ..hkb.bound_world import paired
from ..blue_wave18_ca3_source_gate.gate import require

def revise(owner,context,axes,group,shift,salt):
    require(group in (0,1) and shift in (1,2),'predeclared sparse revision group')
    _,body=owner.views();packets=[];events=set();a,b,z=axes
    for _,r in body._active.values():
        if r.context!=context:continue
        row=dict(r.after);x=row[a].index(1.)
        if x!=group or int(sha256(f'{salt}:{r.event}'.encode()).hexdigest()[:16],16)/2**64>=.5:continue
        j=row[z].index(1.);row[z]=tuple(float(k==(j+shift)%3)for k in range(3));events.add(r.event)
        packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),row,place=(r.scope,r.context,r.time),revision=r.revision+1))
    require(len(packets)==2*len(events) and bool(events),'paired real observed revisions')
    old=owner.digest()
    for i in range(0,len(packets),256):owner.revise(tuple(packets[i:i+256]),expected_digest=owner.digest())
    require(old!=owner.digest(),'real owner revision')
    return len(packets),tuple(sorted(events))

def audit(seed):
    _,initial,_,_=design(seed);M,C,U,H=source_fixture(seed+17000)
    require(M.digest()==initial.owner.digest(),'canonical source baseline')
    ctx=initial.locations[1][1];salt0=seed+103;salt1=seed+211
    M0=ExperienceCore.restore(M.snapshot());U0=ExperienceCore.restore(U.snapshot())
    a,ev0=revise(M0,ctx,initial.axes,0,1,salt0);h,hev0=revise(U0,ctx,initial.axes,0,1,salt0)
    s0,r0=refit(initial,M0,C)
    M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot())
    b,e0=revise(M1,ctx,initial.axes,0,2,salt0);bh,he0=revise(U1,ctx,initial.axes,0,2,salt0)
    require(e0==ev0 and he0==hev0,'same actual conflicting sources resolved')
    c,e1=revise(M1,ctx,initial.axes,1,1,salt1);ch,he1=revise(U1,ctx,initial.axes,1,1,salt1)
    require(not set(e0)&set(e1)and not set(he0)&set(he1),'disjoint changed tuples')
    s1,r1=refit(s0,M1,C)
    M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot())
    d,re0=revise(M2,ctx,initial.axes,0,1,salt0);dh,rhe0=revise(U2,ctx,initial.axes,0,1,salt0)
    e,re1=revise(M2,ctx,initial.axes,1,2,salt1);eh,rhe1=revise(U2,ctx,initial.axes,1,2,salt1)
    require(re0==e0 and re1==e1 and rhe0==he0 and rhe1==he1,'exact inverse observed history')
    s2,r2=refit(s1,M2,C)
    require(s0.model.topology==s1.model.topology==s2.model.topology,'fixed theta')
    result=dict(seed=seed,native_ticks=0,actual_source_revisions=[a,b+c,d+e],held_source_revisions=[h,bh+ch,dh+eh],owner_pins=[s.owner.digest()for s in (s0,s1,s2)],source_pins=[s.model.source_pin for s in (s0,s1,s2)],refits=[r0,r1,r2],policies={})
    for policy in ('fit_threshold','fit_cal_corroborated','direct_tuple'):
        L=[];stages=[]
        for s,Ux in ((s0,U0),(s1,U1),(s2,U2)):
            lease=direct_compile(s,C)if policy=='direct_tuple'else compile_fast(s,C,policy=policy);L.append(lease)
            states=dict((k,v)for k,_,v in (direct_query(s,lease)if policy=='direct_tuple'else query_batch(s,lease)));truth={};dist={}
            for i,held in enumerate(H):
                cc=Counter((k,z)for k,z,_ in extract(Ux,held,s,'validate',i))
                for k in ALL:
                    if k[2]!=i:continue
                    n=tuple(cc[k,j]for j in range(3));require(sum(n)>=6,'independent held support');truth[k]=n.index(max(n))if max(n)/sum(n)>=.8 else 3;dist[k]=n
            stages.append(dict(lease=lease.digest(),guards=()if policy=='direct_tuple'else lease.guards,rows=[dict(key=k,state=states[k],held_state=truth[k],held_distribution=dist[k])for k in ALL]))
        a,b,c=[{r[0]:r for r in ll.rows}for ll in L];protected=[k for k in a if k[2]!=1 or k[0]==2]
        require(all(a[k]==b[k]for k in protected),'unrelated tuple state, posterior and witnesses exact')
        require(all(a[k][1:-1]==c[k][1:-1]for k in a),'M2 semantic exact')
        R=[{tuple(r['key']):r for r in s['rows']}for s in stages];directions={}
        for name,group in [('resolved',0),('new_conflict',1),('protected',2)]:
            keys=[k for k in ALL if k[2]==1 and k[0]==group]
            directions[name]=dict(n=len(keys),independent_transitions=[(R[0][k]['held_state'],R[1][k]['held_state'])for k in keys],correct_M0=sum(R[0][k]['state']==R[0][k]['held_state']for k in keys),correct_M1=sum(R[1][k]['state']==R[1][k]['held_state']for k in keys),correct_both=sum(R[0][k]['state']==R[0][k]['held_state']and R[1][k]['state']==R[1][k]['held_state']for k in keys))
        result['policies'][policy]=dict(protected_exact=len(protected),restored_semantic=len(a),protected_query_exact=sum(R[0][k]['state']==R[1][k]['state']for k in protected),restored_query_exact=sum(R[0][k]['state']==R[2][k]['state']for k in a),stages=stages,directions=directions)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in a.seeds:
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0)
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,'pass'if 'policies'in r else r['error'],flush=True)
