"""Actual GUARD distribution shift stress: preserve exact independently
witnessed unrelated prior knowledge, refuse changed/conflicting tuples.
A no-op value revision changes provenance in one otherwise stable tuple.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace
from .fixture import design,source_fixture
from .wave22_fixed_theta import refit
from .wave23_local_state_fast import compile_fast,query_batch
from .wave23_prior_locality_v2 import compile_carry,query_carry
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..hkb.bound_world import paired
from ..blue_wave18_ca3_source_gate.gate import require

def audit(seed):
    _,old,_,_=design(seed);M,C,U,H=source_fixture(seed+17000)
    require(M.digest()==old.owner.digest(),'canonical original')
    a,b,z=old.axes;G=observations(M,C[1][2],FACETS,'validate')
    changed={r.entity for r in G if r.labels[FACETS.index(a)]!=2}
    no_op={r.entity for r in G if r.labels[FACETS.index(a)]==2 and r.labels[FACETS.index(b)]==2}
    require(len(changed)>=24 and bool(no_op),'observed perturbation roster')
    M1=ExperienceCore.restore(M.snapshot());_,body=M1.views();packets=[]
    for _,r in body._active.values():
        if r.left not in changed|no_op:continue
        row=dict(r.after);lab=row[z].index(1.)
        if r.left in changed:row[z]=tuple(float(j==(lab+1)%3)for j in range(3))
        packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),row,place=(r.scope,r.context,r.time),revision=r.revision+1))
    require(len(packets)==2*(len(changed)+len(no_op)),'paired source stress')
    for i in range(0,len(packets),256):M1.revise(tuple(packets[i:i+256]),expected_digest=M1.digest())
    new,rr=refit(old,M1,C)
    L0=compile_fast(old,C);L1=compile_fast(new,C)
    carry=compile_carry(old,L0,new,L1);Q=query_carry(old,L0,new,L1,carry)
    oldrows={r[0]:r for r in L0.rows};newrows={r[0]:r for r in L1.rows}
    expected=[k for k in oldrows if k[2]==1 and k[0]==2 and k[1]!=2]
    ret=[k for k,status,state,w in Q if status=='retained_prior_local_evidence']
    # If global guard never failed, there is no special authority advantage.
    global_failed=not L1.guards[1][1]
    require(not any(k[0]!=2 or k[1]==2 or k[2]!=1 for k in ret),'no changed/noop witness escalation')
    require(not global_failed or set(ret)==set(expected),'only exact unchanged local evidence retained')
    negatives=[]
    for s,ll,c in [(old,L0,replace(carry,rows=carry.rows[::-1])),(old,L1,carry),(new,L0,carry)]:
        try:query_carry(s,ll,new,L1,c);negatives.append(False)
        except ValueError:negatives.append(True)
    require(all(negatives),'stale and forged certificates refused')
    return dict(seed=seed,native_ticks=0,source_revisions=len(packets),actual_changed_guard_entities=len(changed),actual_noop_revision_entities=len(no_op),global_guard_failed=global_failed,guard_before=L0.guards,guard_after=L1.guards,protected_local_exact=sum(oldrows[k]==newrows[k]for k in expected),retained=ret,changed_refused=sum(status=='refused'and k[2]==1 and k[0]!=2 for k,status,state,w in Q),noop_refused=next(status=='refused'for k,status,state,w in Q if k==(2,2,1)),negatives_refused=sum(negatives),theta_fixed=rr['theta_fixed'],rows=Q)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in a.seeds:
        try:r=audit(seed)
        except Exception as e:r=dict(seed=seed,error=type(e).__name__+': '+str(e),native_ticks=0)
        rows.append(r);a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed, r.get('global_guard_failed',r.get('error')),flush=True)
