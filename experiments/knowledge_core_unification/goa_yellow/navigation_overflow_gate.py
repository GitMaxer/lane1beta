"""Experimental complete-only geometry gate, never a partial top-k answer.

A scan may stop after independently qualifying k+1 DISTINCT active subjects:
then the requested complete candidate contract is impossible, irrespective of
unseen scores. Return only a positive lower bound on cardinality and witness
indices, not a count, rank, truth, or alternative list. Positive completeness
still requires full independent candidate replay. No new geometry or HKB write.
"""
from dataclasses import dataclass
from math import fsum
from .extraction import _vector,_name,NavigationSeed,NavigationBatch,SeedHit
from .navigation_screen import _identity,_Meter,_Limit,_load,_exact,_producer,independent_scan,independent_sparse_scan,ScreenCost
from .navigation_multirole import MultiRoleNavigationIntent
from .law_catalog import MAX_WORK

_independent_sparse_scan=independent_sparse_scan

@dataclass(frozen=True)
class RoleSelectivity:
    role:str
    applicable:tuple[str,...]
    mismatch:tuple[str,...]

@dataclass(frozen=True)
class CompleteGate:
    status:str
    hits:tuple
    exact_qualified_count:int|None
    lower_bound:int
    overflow_witness_indices:tuple[int,...]
    role_partition:tuple[RoleSelectivity,...]
    producer_examined:int
    verifier_examined:int
    current_pin_verified:bool
    cost:ScreenCost
    @property
    def work_units(self):return self.cost.work_units

def _witness_replay(world,intent,nav,indices,m):
    """Independent exact witness proof; no earlier score or dedup state trusted."""
    q=intent.request
    m.pay('candidate_reads',len(indices)+len(q.active_zones));active=set(q.active_zones)
    if type(indices)is not tuple or len(indices)!=intent.max_seeds+1 or len(set(indices))!=len(indices):
        return False,0
    m.pay('conversion_coordinates',64);m.pay('norm_coordinates',64);m.pay('division_coordinates',64)
    u=_vector(q.cue);seen=set()
    examined=0
    for j in indices:
        m.pay('candidate_reads');examined+=1
        if type(j)is not int or not 0<=j<min(len(nav.candidates),intent.max_candidates):return False,examined
        c=nav.candidates[j]
        if (type(c)is not NavigationSeed or not _name(c.subject) or type(c.zone)is not int or c.zone<0
            or active and c.zone not in active or world.entities.get(c.subject)is None or c.subject in seen):return False,examined
        m.pay('conversion_coordinates',64);m.pay('norm_coordinates',64);m.pay('division_coordinates',64)
        try:v=_vector(c.vector)
        except ValueError:return False,examined
        m.pay('product_coordinates',64);m.pay('sum_coordinates',64)
        if max(-1.,min(1.,fsum(a*b for a,b in zip(u,v))))<q.min_score:return False,examined
        seen.add(c.subject)
    return True,examined

def _early_producer(world,intent,nav,m,*,stop):
    q=intent.request;raw,norm=_load(q.cue,m);m.pay('division_coordinates',64)
    u=tuple(v/norm for v in raw);m.pay('candidate_reads',64+len(q.active_zones))
    inds=tuple(i for i,v in enumerate(u) if v!=0.);active=set(q.active_zones)
    hits={};witness={};valid=len(nav.candidates)<=intent.max_candidates;examined=0
    for j in range(min(len(nav.candidates),intent.max_candidates)):
        m.pay('candidate_reads');examined+=1;c=nav.candidates[j]
        if type(c)is not NavigationSeed or not _name(c.subject) or type(c.zone)is not int or c.zone<0:
            valid=False;continue
        if active and c.zone not in active:continue
        if world.entities.get(c.subject)is None:valid=False;continue
        try:v,n=_load(c.vector,m)
        except ValueError:valid=False;continue
        score=_exact(u,v,n,inds,m)
        if score<q.min_score:continue
        m.pay('ranking',2)
        h=SeedHit(c.subject,c.zone,score);p=hits.get(c.subject)
        if p is None:
            hits[c.subject]=h
            if len(witness)<=intent.max_seeds:witness[c.subject]=j
        elif (-score,c.zone)<(-p.score,p.zone):hits[c.subject]=h
        if stop and len(witness)>intent.max_seeds:
            m.pay('ranking',len(witness))
            return None,None,False,tuple(witness.values()),examined
    if len(witness)>intent.max_seeds:
        m.pay('ranking',len(witness))
        return None,None,False,tuple(witness.values()),examined
    m.pay('ranking',len(hits)*(1+len(hits).bit_length()))
    ordered=tuple(sorted(hits.values(),key=lambda x:(-x.score,x.subject,x.zone)))
    return ordered,len(ordered),valid,(),examined

def _role_partition(world,roles,hits,m):
    """Only applicability, never an observation or filter on geometric hits."""
    m.pay('interpretation',len(roles)+len(hits))
    by_kind={};all_subjects=tuple(h.subject for h in hits)
    for h in hits:by_kind.setdefault(world.entities.get(h.subject),set()).add(h.subject)
    out=[]
    for role in roles:
        r=world.schema.get(role)
        if r is None:raise ValueError('unknown_role')
        m.pay('interpretation',len(hits))
        s=by_kind.get(r.domain,set())
        out.append(RoleSelectivity(role,tuple(x for x in all_subjects if x in s),tuple(x for x in all_subjects if x not in s)))
    return tuple(out)

def _verify_partition(world,roles,hits,parts,m):
    m.pay('interpretation',len(roles))
    if type(parts)is not tuple or len(parts)!=len(roles):return False
    for role,p in zip(roles,parts):
        m.pay('interpretation',1+len(hits))
        r=world.schema.get(role)
        if r is None or type(p)is not RoleSelectivity or p.role!=role:return False
        yes=[];no=[]
        for h in hits:(yes if world.entities.get(h.subject)==r.domain else no).append(h.subject)
        if (p.applicable,p.mismatch)!=(tuple(yes),tuple(no)):return False
    return True

def read_complete_gate(binding,world,intent,nav,*,budget,method='early',partition=True):
    """Equal-work geometry gate stage only; independent role applicability optional.

    No current slot output; caller must use an independently current typed
    slot read afterwards. This detached experiment is not a second store.
    """
    if type(intent)is not MultiRoleNavigationIntent or type(nav)is not NavigationBatch or type(budget)is not int or not 0<=budget<=MAX_WORK or method not in ('early','early_sparse','late','exact','screened','adaptive_spread') or type(partition)is not bool:
        raise ValueError('explicit bounded complete-only geometry gate required')
    q=intent.request;m=_Meter(budget);scope=world.scope_versions.get(q.context,'')
    examined=reexamined=0;reserve=False
    def finish(status,hits=(),count=None,lower=0,witness=(),parts=()):
        nonlocal reserve
        current=False
        if reserve:
            m.cap+=4;m.pay('identity',4);reserve=False
            current=_identity(binding,world,q,nav,scope)
        if not current:
            status='unqualified' if status=='deferred' else 'refused';hits=();count=None;lower=0;witness=();parts=()
        return CompleteGate(status,hits,count,lower,witness,parts,examined,reexamined,current,ScreenCost(**m.c))
    try:
        m.pay('identity',4)
        if not _identity(binding,world,q,nav,scope):return finish('refused')
        if m.remaining<4:return finish('deferred')
        m.cap-=4;reserve=True
        m.pay('identity',len(q.roles))
        if any(world.schema.get(r)is None for r in q.roles):return finish('refused')
        if method in ('early','early_sparse','late'):
            hits,count,complete,witness,examined=_early_producer(world,intent,nav,m,stop=method!='late')
            if witness:
                ok,reexamined=_witness_replay(world,intent,nav,witness,m)
                return finish('overflow_witness' if ok else 'refused',lower=len(witness) if ok else 0,witness=witness if ok else ())
        else:
            scan=_producer(world,intent,nav,m,method!='exact',method=='adaptive_spread',method=='adaptive_spread')
            hits,count,complete,examined=scan.hits,scan.qualified,scan.complete_batch,scan.scanned
        oracle=(_independent_sparse_scan if method=='early_sparse' else independent_scan)(world,intent,nav,m);reexamined=oracle.scanned
        if (hits,count,complete,examined)!=(oracle.hits,oracle.qualified,oracle.complete_batch,oracle.scanned):return finish('refused')
        if not complete:return finish('incomplete',lower=count)
        parts=_role_partition(world,q.roles,hits,m) if partition else ()
        if partition and not _verify_partition(world,q.roles,hits,parts,m):return finish('refused')
        return finish('complete',hits,count,count,parts=parts)
    except _Limit:return finish('deferred')
    except (ValueError,TypeError,KeyError,AttributeError):return finish('refused')
