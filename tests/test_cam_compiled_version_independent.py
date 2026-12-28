"""Independent pure metadata proof. No native owner, DHT, Torch, or release."""
from dataclasses import FrozenInstanceError
from random import Random
import numpy as np
import pytest
from tools.probes.cam_research.cam_context import FactKey, FactVersion, VersionLedger, VersionResult
from tools.probes.cam_research.cam_compiled_version import CompiledVersionLedger


def independent_oracle(ledger,key,valid,known):
    acquired=[r for r in ledger.records if r.key==key and r.acquired_at<=known]
    if not acquired:return VersionResult('unknown',None,(),reason='no_acquired_evidence')
    valid_rows=[r for r in acquired if r.valid_from<=valid and (r.valid_until is None or valid<r.valid_until)]
    if not valid_rows:return VersionResult('unknown',None,(),reason='no_applicable_validity')
    # Independent path: memoized recursive ancestor set in acquisition order,
    # no interval prefix or bit arithmetic and no native VersionLedger.query.
    ancestry={}
    for r in acquired:
        ancestry[r.record_id]=frozenset(r.supersedes).union(*(ancestry[p] for p in r.supersedes))
    removed=set().union(*(ancestry[r.record_id] for r in valid_rows))
    active=[r for r in valid_rows if r.record_id not in removed]
    ids=tuple(sorted(r.record_id for r in active));values=tuple(sorted({r.value for r in active if r.value is not None}));unknown=any(r.value is None for r in active)
    if not values:return VersionResult('unknown',None,ids,reason='explicit_unknown')
    if unknown:return VersionResult('conflict',None,ids,values,'unknown_conflicts_with_assertion')
    if len(values)>1:return VersionResult('conflict',None,ids,values,'contradictory_assertions')
    return VersionResult('known',values[0],ids)


def make_ledger(seed,n,n_keys,large=False):
    rng=Random(seed);keys=[FactKey(f'e{i%3}',f'r{i%2}',f'ctx{i}') for i in range(n_keys)];history={k:[] for k in keys};rows=[]
    clock=(2**53+17) if large else -20
    valid_origin=(2**53+123) if large and seed%2 else -10
    for i in range(n):
        clock+=rng.choice([0,0,1,2,7]);k=rng.choice(keys);prior=history[k]
        parents=tuple(rng.sample(prior,min(len(prior),rng.randrange(5))))
        v0=valid_origin+rng.randrange(-40,80)
        if abs(valid_origin)<1000 and seed%3==0:v0+=rng.choice((0.,.25,.5,.75))
        v1=None if rng.randrange(4)==0 else v0+rng.choice([1,2,3,7,30])
        ident=f'r{seed}-{i}';rows.append(FactVersion(ident,k,rng.choice([None,'a','b','a','c']),clock,v0,v1,'observed',parents));prior.append(ident)
    return VersionLedger(tuple(rows)),keys


def test_manual_half_open_transitive_same_clock_conflict_and_missing():
    k=FactKey('e','r','A');other=FactKey('e','r','B');missing=FactKey('e','r','C');t=2**53+17
    rows=[FactVersion('a',k,'old',t,0,None,'s'),FactVersion('b',k,'new',t+1,2,5,'s',('a',)),
          FactVersion('c',k,'latest',t+1,4,8,'s',('b',)),FactVersion('x',other,'peer',t+1,0,None,'s'),
          FactVersion('u',k,None,t+2,5,7,'s'),FactVersion('z',k,'independent',t+2,7,9,'s')]
    l=VersionLedger(tuple(rows));c=CompiledVersionLedger(l)
    cases=[(k,2,t-1,('unknown',None,(),'no_acquired_evidence')),
           (k,-1,t,('unknown',None,(),'no_applicable_validity')),
           (k,2,t,('known','old',('a',),'')),
           (k,2,t+1,('known','new',('b',),'')),
           (k,4,t+1,('known','latest',('c',),'')),
           (k,5,t+2,('conflict',None,('c','u'),'unknown_conflicts_with_assertion')),
           (k,7,t+2,('conflict',None,('c','z'),'contradictory_assertions')),
           (k,8,t+2,('conflict',None,('a','z'),'contradictory_assertions')),
           (k,9,t+2,('known','old',('a',),'')),
           (other,4,t+1,('known','peer',('x',),'')),
           (missing,4,t+2,('unknown',None,(),'no_acquired_evidence'))]
    for key,v,at,want in cases:
        r=c.query(key,valid_at=v,known_at=at)
        assert (r.status,r.value,r.supporting_records,r.reason)==want
        assert r==l.query(key,valid_at=v,known_at=at)==independent_oracle(l,key,v,at)


@pytest.mark.parametrize('seed,n,nkeys,large',[(31,8,1,False),(37,32,4,True),(41,64,4,False),(43,96,8,True),(47,128,4,False),(53,256,8,True),(59,512,8,True)])
def test_deterministic_randomized_differential(seed,n,nkeys,large):
    l,keys=make_ledger(seed,n,nkeys,large);c=CompiledVersionLedger(l);rng=Random(seed+100)
    boundaries=sorted({x for r in l.records for x in (r.valid_from,r.valid_until)if x is not None});clocks=sorted({r.acquired_at for r in l.records});missing=FactKey('missing','r','ctx')
    for i in range(600):
        key=rng.choice(keys+[missing]);v=rng.choice(boundaries)+rng.choice([-1,0,1]);at=rng.choice(clocks)+rng.choice([-1,0,1]);
        got=c.query(key,valid_at=v,known_at=at)
        assert got==l.query(key,valid_at=v,known_at=at)==independent_oracle(l,key,v,at)
    assert c.ledger is l
    with pytest.raises(TypeError):c.plans[keys[0]]=None
    with pytest.raises(FrozenInstanceError):c.plans[keys[0]].records=()


def test_empty_and_malformed_admission_clock_types_and_capacity():
    k=FactKey('e','r','ctx');zero=VersionLedger();c=CompiledVersionLedger(zero)
    assert c.query(k,valid_at=-3,known_at=2**80)==zero.query(k,valid_at=-3,known_at=2**80)
    for bad in (None,(),object()):
        with pytest.raises(ValueError):CompiledVersionLedger(bad)
    l,_=make_ledger(71,513,8,True)
    with pytest.raises(ValueError):CompiledVersionLedger(l)
    l,_=make_ledger(73,512,8,True);assert CompiledVersionLedger(l).ledger is l
    for v in (True,np.bool_(False),float('nan'),float('inf'),float('-inf'),'1',None,complex(1)):
        for fn in (zero.query,c.query):
            with pytest.raises(ValueError):fn(k,valid_at=v,known_at=0)
            with pytest.raises(ValueError):fn(k,valid_at=0,known_at=v)
    for fn in (zero.query,c.query):
        with pytest.raises(ValueError):fn('wrong',valid_at=0,known_at=0)
    exact=2**53+17;r=FactVersion('a',k,'v',exact,exact,exact+2,'s');l=VersionLedger((r,));c=CompiledVersionLedger(l)
    assert c.query(k,valid_at=np.int64(exact),known_at=np.int64(exact)).value=='v'
    assert c.query(k,valid_at=np.int64(exact+2),known_at=np.int64(exact)).reason=='no_applicable_validity'
    # Compare actual binary64 value and exact integer; do not silently coerce integer clocks.
    assert c.query(k,valid_at=float(exact),known_at=exact)==l.query(k,valid_at=float(exact),known_at=exact)
    with pytest.raises(ValueError):VersionLedger((r,FactVersion('b',k,'v',exact-1,0,1,'s')))
    with pytest.raises(ValueError):VersionLedger((r,FactVersion('b',FactKey('o','r','ctx'),'v',exact+1,0,1,'s',('a',))))
