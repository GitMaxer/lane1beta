"""Predeclared two-seed CPU experiments A–D of issue #114.
Synthetic algebraic mechanism tests, NOT native acquired semantics.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .distributed import Memory,Witness,learn_theta,unit,hashparts

CONTEXTS=('workshop','laboratory','unseen-context')
ROLES=('transform','exchange')
def random_vec(rng,d):
    return unit(np.exp(1j*rng.uniform(-np.pi,np.pi,d)))

def err(a,b):
    return None if a is None else float(np.mean(abs(a-b)**2))

def match(a,b):
    return a is not None and err(a,b)<1e-4

def experiment(seed,width):
    rng=np.random.default_rng(seed+width);d=width//2
    perms={r:rng.permutation(d) for r in ROLES}
    phases={(c,r):random_vec(rng,d) for c in CONTEXTS[:2] for r in ROLES}
    truth=lambda x,c,r:unit(x[perms[r]]*phases[c,r])
    pairs={}
    for role in ROLES:
        pairs[role]=[]
        for j in range(24):
            x=random_vec(rng,d);pairs[role].append((f'theta-{role}-{j}',x,truth(x,CONTEXTS[0],role)))
    theta=learn_theta(width,CONTEXTS,ROLES,pairs,seed)
    m=Memory(theta);frozen_pin=theta.pin
    def acquire(c,r,count,tag,apply):
        receipt=[]
        for j in range(count):
            x=random_vec(rng,d);y=apply(x)
            w=Witness(c,r,f'{tag}-{j}',f'{tag}-source-{j}',x,y)
            assert m.acquire(w);receipt.append(w.pin)
        return receipt
    ids={}
    for c in CONTEXTS[:2]:
        for r in ROLES:
            ids[c,r]=acquire(c,r,4,f'A-{c}-{r}',lambda x,c=c,r=r:truth(x,c,r))
    before=m.pin;before_bytes=len(m.payload())
    # novel held inputs, all sequences absent from calibration/witness journal
    queries=[random_vec(rng,d) for _ in range(24)]
    comparisons={k:[] for k in ('distributed','flat_phase_table','independent_marginal','nearest_vector','shuffled_order','inverse')}
    start=time.perf_counter()
    for x in queries:
        end=truth(truth(x,CONTEXTS[0],ROLES[0]),CONTEXTS[0],ROLES[1])
        trace=m.compose(x,CONTEXTS[0],ROLES)
        comparisons['distributed'].append(err(trace[-1].inferred,end))
        comparisons['inverse'].append(err(m.read(trace[0].inferred,CONTEXTS[0],ROLES[0],inverse=True).inferred,x))
        # Equal information: same role correspondence and unbound phase
        # estimates directly computed from the active paired observations.
        y=x;z=x;v=x
        for r in ROLES:
            rows=m.active(CONTEXTS[0],r);p=theta.perm(r)
            y=unit(y[p]*unit(np.mean([w.y*w.x[p].conj() for w in rows],axis=0)))
            z=unit(z*unit(np.mean([w.y*w.x.conj() for w in rows],axis=0)))
            v=max(rows,key=lambda w:float(np.real(np.vdot(w.x,v)))).y
        comparisons['flat_phase_table'].append(err(y,end))
        comparisons['independent_marginal'].append(err(z,end))
        comparisons['nearest_vector'].append(err(v,end))
        wrong=m.compose(x,CONTEXTS[0],tuple(reversed(ROLES)))
        comparisons['shuffled_order'].append(err(wrong[-1].inferred,end))
    elapsed=time.perf_counter()-start
    # Matched frozen query; B changes one relation, with wrong-context, conflict,
    # sham/self, revoke and two A->B->A cycles. Unrelated relation is protected.
    x=queries[0];c,r=CONTEXTS[0],ROLES[0]
    old=truth(x,c,r);unchanged=m.read(x,CONTEXTS[1],r).inferred
    protected=m.read(x,c,ROLES[1]).inferred
    newphase=unit(-phases[c,r]);new=lambda z:unit(z[perms[r]]*newphase)
    # Independent evidence but incompatible with extant relation: refuse.
    conflict=acquire(c,r,4,'B-conflict',new)
    conflict_read=m.read(x,c,r)
    for pin in ids[c,r]:assert m.revoke(pin)
    after=m.read(x,c,r)
    after_pin=m.pin;after_bytes=len(m.payload())
    # sham/self writes never become witnesses; no source or state mutation
    p0=m.pin
    assert not m.acquire(Witness(c,r,'self','prediction',x,new(x),'prediction'))
    assert not m.acquire(Witness(c,r,'sham','sham',x,new(x),'sham'))
    assert m.pin==p0
    unknown=m.read(x,CONTEXTS[2],r)
    wrong=m.read(x,'unknown',r)
    # exact factual lane on witnessed cue and inferred lane on novel cue
    witnessed=m.active(c,r)[0]
    fact=m.read(witnessed.x,c,r)
    readonly=Memory(theta,read_only=True)
    no_write=not readonly.acquire(witnessed) and readonly.read(x,c,r).inferred is None
    # Read-only M control seeded from A then locked (same data, not empty).
    locked=Memory(theta)
    for w in m._events.values():
        if w.group.startswith('A-'):locked.acquire(w)
    locked.read_only=True
    locked_denied=not locked.acquire(witnessed)
    # Weights-only control: same representation, direct re-fit coefficients
    # storing phase as parameters instead of updating an independent M.
    # Exact equivalence expected with orthogonal keys; no advantage claim.
    weights_only={}
    for qctx in CONTEXTS[:2]:
        for role in ROLES:
            rows=m.active(qctx,role);p=theta.perm(role)
            weights_only[qctx,role]=unit(np.mean([w.y*w.x[p].conj() for w in rows],axis=0))
    weight_output=unit(x[theta.perm(r)]*weights_only[c,r])
    b_control=dict(change_content=match(after.inferred,new(x)),old_content_diff=err(after.inferred,old),
        fixed_theta=theta.pin==frozen_pin,changed_m=after_pin!=before,
        unchanged_context=match(m.read(x,CONTEXTS[1],r).inferred,unchanged),
        protected_relation=match(m.read(x,c,ROLES[1]).inferred,protected),
        conflict_refused=conflict_read.inferred is None and conflict_read.status=='conflict_or_unstable',
        wrong_context_refused=unknown.inferred is None and wrong.inferred is None,
        novel_query_no_fact=after.witnessed is None and not after.factual_mask.any(),
        exact_witness_separate=match(fact.witnessed,witnessed.y) and bool(fact.factual_mask.all()) and len(fact.source_pins)==1,
        self_sham_unchanged=m.pin==p0,read_only_unchanged=locked_denied and match(locked.read(x,c,r).inferred,old),
        readonly_empty_denied=no_write,weights_only_changed=match(weight_output,new(x)),
        weights_only_parameter_bytes=sum(v.nbytes for v in weights_only.values()))
    cycles=[]
    for j in range(2):
        for pin in conflict:assert m.revoke(pin)
        absent=m.read(x,c,r)
        a_ids=acquire(c,r,4,f'returnA-{j}',lambda z:truth(z,c,r))
        a=m.read(x,c,r)
        for pin in a_ids:assert m.revoke(pin)
        conflict=acquire(c,r,4,f'returnB-{j}',new)
        b=m.read(x,c,r)
        cycles.append(dict(revoke_refused=absent.inferred is None,retained_A=match(a.inferred,old),
            acquired_B=match(b.inferred,new(x)),unrelated_retained=match(m.read(x,c,ROLES[1]).inferred,protected),
            theta_unchanged=theta.pin==frozen_pin))
    # Duplicate raw evidence under new group must not count.
    prior=m.active(c,r)[0];p0=m.pin
    duplicate_refused=not m.acquire(Witness(c,r,'duplicate-group','duplicate-source',prior.x,prior.y)) and p0==m.pin
    stress=[]
    for corrupt in (0,1,3,6,20):
        sm=Memory(theta)
        for j in range(20):
            z=random_vec(rng,d)
            v=random_vec(rng,d) if j<corrupt else unit(truth(z,c,r)*np.exp(1j*rng.normal(0,.15,d)))
            assert sm.acquire(Witness(c,r,f'stress-{j}',f'stress-source-{j}',z,v))
        held=[random_vec(rng,d) for _ in range(24)]
        readings=[sm.read(z,c,r) for z in held]
        errors=[err(q.inferred,truth(z,c,r)) for q,z in zip(readings,held)]
        accepted=[e for e in errors if e is not None]
        stress.append(dict(corrupted_groups=corrupt,total_groups=20,held=24,accepted=len(accepted),
            correct=sum(e<.1 for e in accepted),false_confident=sum(e>=.1 for e in accepted),
            mean_squared_error=float(np.mean(accepted)) if accepted else None,
            coherence=readings[0].coherence,status=readings[0].status))
    # Measured inference cost, separate from journal checks.
    # Cache same full-information direct phase table to compare operator-only
    # latency (both compositions omit factual lookup here).
    phase_table={(c0,r0):unit(np.mean([w.y*w.x[theta.perm(r0)].conj() for w in m.active(c0,r0)],axis=0))
                 for c0 in CONTEXTS[:2] for r0 in ROLES}
    timings={}
    for mode in ('distributed','flat_phase_table'):
        t0=time.perf_counter()
        for z in queries*5:
            for role in ROLES:
                op=m.operator(CONTEXTS[0],role)[0] if mode=='distributed' else phase_table[CONTEXTS[0],role]
                z=unit(z[theta.perm(role)]*op)
        timings[mode]=(time.perf_counter()-t0)/(len(queries)*5)*1e6
    reloaded=Memory.from_payload(theta,m.payload())
    reopen_exact=reloaded.pin==m.pin and reloaded.payload()==m.payload() and np.array_equal(reloaded.read(x,c,r).inferred,m.read(x,c,r).inferred)
    assert reopen_exact
    result=dict(seed=seed,width_real=width,theta_pin=frozen_pin,theta_role_coordinates_correct={r:int(np.sum(theta.perm(r)==perms[r])) for r in ROLES},
        held_n=len(queries),composition={k:dict(correct=sum(e is not None and e<1e-4 for e in v),mean_squared_complex_error=float(np.mean([e for e in v if e is not None])),abstained=sum(e is None for e in v)) for k,v in comparisons.items()},
        counterfactual=b_control,cycles=cycles,duplicate_refused=duplicate_refused,memory_before=before,memory_after_B=after_pin,memory_final=m.pin,
        bytes=dict(theta=m.theta_bytes,initial_full_M=before_bytes,after_B_full_M=after_bytes,final_full_M=len(m.payload()),distributed_bundle=m.bundle.nbytes,flat_phase_table_same_registered_slots=m.bundle.nbytes,active_witness_vectors=sum(w.x.nbytes+w.y.nbytes for c in CONTEXTS for role in ROLES for w in m.active(c,role))),
        comparison_loop_seconds=elapsed,packed_reopen_exact=reopen_exact,operator_latency_us_per_two_hop=timings,corruption_stress=stress,source_note='deterministic synthetic paired phase/permutation data, no textual or native proof')
    assert all(v for k,v in b_control.items() if isinstance(v,bool)),b_control
    assert all(all(v.values()) for v in cycles)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    res=[experiment(s,w) for s in a.seeds for w in (256,512)]
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['width_real'],r['composition'],r['counterfactual'],flush=True)
if __name__=='__main__':main()
