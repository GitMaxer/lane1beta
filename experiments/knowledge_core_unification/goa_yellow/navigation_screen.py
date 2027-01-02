"""Conservative external 64D cosine threshold screen, no new geometry.

Screen only a strict threshold rejection, never a rank/identity decision.
Current immutable HKB owner pin, independent full candidate rescan, and
existing current typed-slot verifier are required for complete claims.
"""
from dataclasses import dataclass,replace
from math import fsum,hypot,sqrt,isfinite,nextafter,inf
import sys
from .extraction import (NavigationBatch,NavigationSeed,SeedHit,GraphRequest,ExtractionBudget,
    extract_view,verify_current_view,matches_direct_view_request,StaleSnapshot,_vector,_name)
from .navigation_read import NavigationIntent,NavigationRead,CandidateEvidence
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current

_EPS=2.0**-40
class _Limit(Exception):pass
class _Invalid(Exception):pass
@dataclass(frozen=True)
class ScreenCost:
    identity:int=0
    candidate_reads:int=0
    conversion_coordinates:int=0
    norm_coordinates:int=0
    division_coordinates:int=0
    product_coordinates:int=0
    sum_coordinates:int=0
    bound_coordinates:int=0
    bound_scalar:int=0
    ranking:int=0
    extraction:int=0
    verification:int=0
    interpretation:int=0
    @property
    def work_units(self):return sum(vars(self).values())

class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.c={k:0 for k in vars(ScreenCost())};self.used=0
    def pay(self,k,n=1):
        if self.used+n>self.cap:raise _Limit('work_budget')
        self.used+=n;self.c[k]+=n
    @property
    def remaining(self):return self.cap-self.used

@dataclass(frozen=True)
class _Scan:
    hits:tuple
    qualified:int
    complete_batch:bool
    screened:int
    exact_scores:int
    fallbacks:int
    scanned:int

@dataclass(frozen=True)
class ScreenedNavigation:
    read:NavigationRead
    method:str
    cost:ScreenCost
    verified_candidate_set:bool
    qualified_subjects:int
    scanned_candidates:int
    screened_candidates:int
    exact_scores:int
    exact_fallbacks:int
    producer_work:int
    independent_scan_work:int
    @property
    def work_units(self):return self.cost.work_units

def _load(vector,m):
    m.pay('conversion_coordinates',64)
    if type(vector)is not tuple or len(vector)!=64:raise ValueError('malformed_vector')
    floats=[]
    for x in vector:
        if type(x) not in (int,float):raise ValueError('malformed_vector')
        try:v=float(x)
        except OverflowError as e:raise ValueError('malformed_vector') from e
        if not isfinite(v):raise ValueError('malformed_vector')
        floats.append(v)
    m.pay('norm_coordinates',64);norm=hypot(*floats)
    if not isfinite(norm) or norm==0:raise ValueError('malformed_vector')
    return floats,norm

def _exact(q,raw,norm,indices,m):
    n=len(indices);m.pay('division_coordinates',n);m.pay('product_coordinates',n);m.pay('sum_coordinates',n)
    return max(-1.,min(1.,fsum(q[i]*(raw[i]/norm) for i in indices)))

def _score(q,raw,norm,indices,prefix,tail_norm,threshold,m):
    """Return exact score or certified strict rejection (None).

    Normal binary64 hypot <1 ulp, rounded per-coordinate division. Relative
    raw norm error <= 2^-52, actual normalized stored L2 squared upper
    <1+2^-46 including subnormal divisions. Prefix square/product rounding,
    fsum and elementary scalar operations bounded by much larger 2^-40
    absolute guard. Normal candidate norm required; extreme/unsupported
    arithmetic and all boundary cases fall back exactly. Cue tail uses actual
    rounded normalized cue (not ideal coordinate geometry).
    """
    if not prefix or norm<sys.float_info.min or sys.float_info.mant_dig!=53 or sys.float_info.radix!=2 or sys.version_info<(3,10) or sys.implementation.name!='cpython' or sys.float_info.rounds!=1:
        return _exact(q,raw,norm,indices,m),False,False
    n=len(prefix);m.pay('division_coordinates',n);m.pay('product_coordinates',n);m.pay('sum_coordinates',n)
    z=[raw[i]/norm for i in prefix];products={i:q[i]*v for i,v in zip(prefix,z)}
    partial=fsum(products.values())
    m.pay('bound_coordinates',2*n);sq=fsum(v*v for v in z)
    m.pay('bound_scalar',12)
    residual=max(0.,1.+_EPS-sq)
    upper=nextafter(partial+sqrt(residual)*tail_norm+_EPS,inf)
    if upper<threshold and threshold>-1.:return None,True,False
    # Retain exact prefix products only, evaluate remaining canonical terms;
    # all qualified scores are bitwise legacy fsum, including ties.
    m.pay('ranking',len(indices));missing=tuple(i for i in indices if i not in products)
    n2=len(missing);m.pay('division_coordinates',n2);m.pay('product_coordinates',n2)
    for i in missing:products[i]=q[i]*(raw[i]/norm)
    m.pay('sum_coordinates',len(indices))
    return max(-1.,min(1.,fsum(products[i] for i in indices))),False,True

def _producer(world,intent,nav,m,screen,adaptive=False,spread=False):
    q=intent.request;raw,norm=_load(q.cue,m);m.pay('division_coordinates',64)
    normalized=tuple(v/norm for v in raw)
    m.pay('candidate_reads',64+len(q.active_zones));indices=tuple(i for i,v in enumerate(normalized) if v!=0.)
    active=frozenset(q.active_zones);prefix=();tail_norm=0.
    if screen and q.min_score>0.15 and len(indices)>=32 and norm>=sys.float_info.min:
        # Fixed cue-only preflight; no training/hidden candidate selection.
        # Rank a 64-dimensional external cue temporarily, no stored geometry.
        m.pay('ranking',len(indices)*(1+len(indices).bit_length()))
        descending=tuple(sorted(indices,key=lambda i:(-abs(normalized[i]),i)))
        k=min(len(indices)-1, max(8,len(indices)* (2 if q.min_score>=0.85 else 3)//8))
        prefix=descending[:k];tail=descending[k:]
        m.pay('norm_coordinates',len(tail));m.pay('bound_scalar',2)
        tail_norm=nextafter(hypot(*(normalized[i] for i in tail))+_EPS,inf)
    hits={};complete=len(nav.candidates)<=intent.max_candidates;screened=exact=fallbacks=scanned=0
    pilot_count=pilot_net=0;enabled=bool(prefix)
    limit=min(len(nav.candidates),intent.max_candidates)
    if adaptive and spread and enabled and limit>8:
        # Fixed, evenly spaced indices in the already authorized prefix.
        # No candidate data inspected to choose pilot positions, no change to
        # complete candidate membership. A cap cannot return partial proof.
        m.pay('ranking',limit+16)
        sample=tuple(i*(limit-1)//7 for i in range(8));sample_set=set(sample)
        order=sample+tuple(i for i in range(limit) if i not in sample_set)
    else:order=range(limit)
    for j in order:
        m.pay('candidate_reads');scanned+=1;cand=nav.candidates[j]
        if type(cand)is not NavigationSeed or not _name(cand.subject) or type(cand.zone)is not int or cand.zone<0:
            complete=False;continue
        if active and cand.zone not in active:continue
        if world.entities.get(cand.subject)is None:complete=False;continue
        try:raw,norm=_load(cand.vector,m)
        except ValueError:complete=False;continue
        before=m.used
        score,pruned,fallback=_score(normalized,raw,norm,indices,prefix if enabled else (),tail_norm,q.min_score,m)
        if adaptive and enabled and pilot_count<8 and norm>=sys.float_info.min:
            # One-time online pilot: realized score-only metered savings
            # against exact same-coordinate arithmetic, no labels/quality
            # proxy. Disable for this query if prefix scoring loses.
            m.pay('bound_scalar',2);pilot_count+=1
            pilot_net+=3*len(indices)-(m.used-before)
            if pilot_count==8 and pilot_net<=0:enabled=False
        screened+=pruned;exact+=not pruned;fallbacks+=fallback
        if pruned or score<q.min_score:continue
        m.pay('ranking',2);hit=SeedHit(cand.subject,cand.zone,score)
        prev=hits.get(cand.subject)
        if prev is None or (-score,cand.zone)<(-prev.score,prev.zone):hits[cand.subject]=hit
    m.pay('ranking',len(hits)*(1+len(hits).bit_length()))
    ordered=tuple(sorted(hits.values(),key=lambda x:(-x.score,x.subject,x.zone)))
    return _Scan(ordered[:intent.max_seeds],len(ordered),complete and len(ordered)<=intent.max_seeds,screened,exact,fallbacks,scanned)

def independent_scan(world,intent,nav,m):
    """Separate exact full-coordinate legacy-normalization verifier.
    Recompute all admitted records and exact scores; no use of prefix bounds,
    producer candidates, rank receipts, or previously scored values.
    """
    q=intent.request
    m.pay('conversion_coordinates',64);m.pay('norm_coordinates',64);m.pay('division_coordinates',64)
    u=_vector(q.cue);m.pay('candidate_reads',len(q.active_zones));active=set(q.active_zones)
    all_hits=[];valid=len(nav.candidates)<=intent.max_candidates;scanned=0
    for j in range(min(len(nav.candidates),intent.max_candidates)):
        m.pay('candidate_reads');scanned+=1;x=nav.candidates[j]
        if type(x)is not NavigationSeed or not _name(x.subject) or type(x.zone)is not int or x.zone<0:
            valid=False;continue
        if active and x.zone not in active:continue
        if world.entities.get(x.subject)is None:valid=False;continue
        m.pay('conversion_coordinates',64);m.pay('norm_coordinates',64);m.pay('division_coordinates',64)
        try:v=_vector(x.vector)
        except ValueError:valid=False;continue
        m.pay('product_coordinates',64);m.pay('sum_coordinates',64)
        score=max(-1.,min(1.,fsum(a*b for a,b in zip(u,v))))
        if score>=q.min_score:all_hits.append(SeedHit(x.subject,x.zone,score))
    m.pay('ranking',len(all_hits)*(1+len(all_hits).bit_length()))
    ordered=sorted(all_hits,key=lambda x:(-x.score,x.subject,x.zone));seen=set();hits=[]
    for h in ordered:
        m.pay('ranking')
        if h.subject not in seen:seen.add(h.subject);hits.append(h)
    return _Scan(tuple(hits[:intent.max_seeds]),len(hits),valid and len(hits)<=intent.max_seeds,0,0,0,scanned)

def independent_sparse_scan(world,intent,nav,m):
    """Independent exact replay using only truly nonzero normalized cue support.

    All 64 candidate coordinates still validated and normalized by actual
    hypot; omitting finite products with a zero cue leaves fsum unchanged.
    No approximation or learned pruning. Full dense support incurs the same
    coordinate work plus a one-time support admission charge.
    """
    q=intent.request
    m.pay('conversion_coordinates',64);m.pay('norm_coordinates',64);m.pay('division_coordinates',64)
    u=_vector(q.cue)
    m.pay('candidate_reads',64+len(q.active_zones));indices=tuple(j for j,x in enumerate(u) if x!=0.)
    active=set(q.active_zones);valid=len(nav.candidates)<=intent.max_candidates;hits=[];scanned=0
    for j in range(min(len(nav.candidates),intent.max_candidates)):
        m.pay('candidate_reads');scanned+=1;c=nav.candidates[j]
        if type(c)is not NavigationSeed or not _name(c.subject) or type(c.zone)is not int or c.zone<0:
            valid=False;continue
        if active and c.zone not in active:continue
        if world.entities.get(c.subject)is None:valid=False;continue
        m.pay('conversion_coordinates',64);m.pay('norm_coordinates',64)
        if type(c.vector)is not tuple or len(c.vector)!=64 or any(type(x) not in (int,float) for x in c.vector):
            valid=False;continue
        try:raw=tuple(float(x) for x in c.vector);norm=hypot(*raw)
        except (ValueError,TypeError,OverflowError):
            valid=False;continue
        if not isfinite(norm) or norm==0 or not all(isfinite(x) for x in raw):
            valid=False;continue
        n=len(indices);m.pay('division_coordinates',n);m.pay('product_coordinates',n);m.pay('sum_coordinates',n)
        score=max(-1.,min(1.,fsum(u[j]*(raw[j]/norm) for j in indices)))
        if score>=q.min_score:hits.append(SeedHit(c.subject,c.zone,score))
    m.pay('ranking',len(hits)*(1+len(hits).bit_length()));hits.sort(key=lambda h:(-h.score,h.subject,h.zone));seen=set();ordered=[]
    for h in hits:
        m.pay('ranking')
        if h.subject not in seen:seen.add(h.subject);ordered.append(h)
    return _Scan(tuple(ordered[:intent.max_seeds]),len(ordered),valid and len(ordered)<=intent.max_seeds,0,0,0,scanned)



def _identity(binding,world,q,nav,scope):
    return (type(binding)is HKBReadBinding and binding.source_sha256==PINNED_CORE_SHA256
        and type(world)is binding.map_type and _binding_current(binding) and world.version==q.generation
        and world.scope_versions.get(q.context,'')==scope
        and (q.expected_scope_version is None or q.expected_scope_version==scope)
        and (nav.owner,nav.generation,nav.context)==(q.owner,q.generation,q.context)
        and type(nav.candidates)is tuple)

def read_screened_navigation(binding,world,intent,navigation,*,budget,method='screened'):
    return _read_navigation_impl(binding,world,intent,navigation,budget=budget,method=method,verify_candidates=True)

def _read_navigation_impl(binding,world,intent,navigation,*,budget,method,verify_candidates):
    # Private single exact-scan control exists solely for benchmark comparison
    # with legacy selected-slot verification. Screened public calls always
    # independently rescore the bounded candidate set.
    if not verify_candidates and method!='exact':raise ValueError('screen requires independent candidate replay')
    if type(intent)is not NavigationIntent or type(navigation)is not NavigationBatch or method not in ('screened','adaptive','adaptive_spread','exact','exact_sparse'):
        raise ValueError('explicit bounded navigation intent, batch and method required')
    if type(budget)is not int or budget<0:raise ValueError('nonnegative work cap required')
    q=intent.request;m=_Meter(budget);scope=world.scope_versions.get(q.context,'');scan=None;pw=vw=0;cv=False;digest=None;reserved=False;final_checked=False
    def finish(status,reason,alts=(),complete=False,invariant=()):
        nonlocal cv,digest,final_checked
        if reserved and not final_checked:
            m.cap+=4;m.pay('identity',4);final_checked=True
            if not _identity(binding,world,q,navigation,scope):
                cv=False;digest=None;status,reason,alts,complete,invariant='refused','final_current_pin_mismatch',(),False,()
        c=ScreenCost(**m.c);assert c.work_units<=budget
        v=c.verification+vw
        read=NavigationRead(q.owner,q.generation,q.context,budget,status,reason,tuple(alts),complete,
                c.work_units-v-c.interpretation,v,c.interpretation,digest,tuple(invariant))
        return ScreenedNavigation(read,method if verify_candidates else 'exact_single_control',c,cv,scan.qualified if scan else 0,scan.scanned if scan else 0,
            scan.screened if scan else 0,scan.exact_scores if scan else 0,scan.fallbacks if scan else 0,pw,vw)
    try:
        m.pay('identity',4)
        if not _identity(binding,world,q,navigation,scope):return finish('refused','stale_or_unbound_owner')
        # Reserve final exact pin. No same-call caller-supplied receipt.
        if m.remaining<4:raise _Limit('final_pin_reserve')
        m.cap-=4;reserved=True
        try:scan=_producer(world,intent,navigation,m,method not in ('exact','exact_sparse'),method in ('adaptive','adaptive_spread'),method=='adaptive_spread')
        finally:pw=m.used
        if verify_candidates:
            try:replay=(independent_sparse_scan if method=='exact_sparse' else independent_scan)(world,intent,navigation,m)
            finally:vw=m.used-pw
            if (scan.hits,scan.qualified,scan.complete_batch,scan.scanned)!=(replay.hits,replay.qualified,replay.complete_batch,replay.scanned):
                return finish('refused','independent_candidate_set_mismatch')
            cv=True
        alts=[];complete=False
        if scan.hits:
            direct=replace(q,cue=(),subjects=tuple(h.subject for h in scan.hits),active_zones=())
            def shape(cap):
                return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=intent.max_seeds,max_roles=1,
                    max_role_checks=cap,max_lookups=cap,max_rows=min(256,cap),max_edges=min(256,cap),max_nodes=min(128,cap+1))
            view=extract_view(world,direct,shape(m.remaining),owner=q.owner);m.pay('extraction',view.cost.work_units)
            m.pay('interpretation',1+len(direct.roles)+len(direct.subjects))
            if not matches_direct_view_request(view,direct,scope):return finish('refused','requested_view_mismatch')
            # Restore owner-issued exact geometric metadata only, not identity.
            used={h.subject for h in view.seeds};hits=tuple(h for h in scan.hits if h.subject in used)
            view=replace(view,seeds=hits,complete=view.complete and scan.complete_batch)
            v=verify_current_view(world,view,shape(m.remaining),owner=q.owner);m.pay('verification',v.work_units)
            if not v.ok:return finish('refused_or_unresolved','current_view:'+v.reason)
            m.pay('interpretation',4*len(view.edges)+len(view.slots)+len(hits))
            rows={e.id:e for e in view.edges};slots={(s.subject,s.predicate):s for s in view.slots}
            for hit in hits:
                s=slots.get((hit.subject,q.roles[0]));evidence=tuple(rows[i] for i in s.edge_ids) if s else ()
                matching=tuple(e for e in evidence if intent.source_group is None or e.source==intent.source_group)
                subset=tuple(e for e in matching if intent.object is None or e.object==intent.object)
                m.pay('interpretation',len(subset)*(1+len(subset).bit_length()))
                values=tuple(sorted({e.object for e in subset}))
                if s is None or s.status=='truncated':status,why='unresolved','slot_not_closed'
                elif s.status=='conflict':status,why='conflict','functional_clash'
                elif s.status=='missing':status,why='unresolved','open_world_missing'
                elif not matching:status,why='unresolved','requested_source_not_observed'
                elif not subset:status,why='unresolved','requested_object_not_observed'
                else:status,why='observed_alternative','current_closed_slot'
                alts.append(CandidateEvidence(hit.subject,hit.zone,hit.score,status,why,values if status=='observed_alternative' else (),evidence,tuple(e.id for e in matching)))
            complete=view.complete;digest=view.view_digest
        m.cap+=4;m.pay('identity',4);final_checked=True
        if not _identity(binding,world,q,navigation,scope):cv=False;digest=None;return finish('refused','final_current_pin_mismatch')
        if not alts:return finish('unresolved','no_qualified_navigation_candidates' if scan.complete_batch else 'bounded_candidate_or_slot_truncation')
        if not complete:return finish('alternatives_incomplete','bounded_candidate_or_slot_truncation',alts)
        if any(x.status!='observed_alternative' for x in alts):return finish('ambiguous_or_unresolved','at_least_one_candidate_not_resolved',alts,True)
        if len(alts)==1:return finish('single_candidate_alternative','navigation_not_identity',alts,True)
        first=alts[0].values
        if all(x.values==first for x in alts):return finish('invariant_over_selected','navigation_identity_remains_unknown',alts,True,first)
        return finish('ambiguous','distinct_current_alternative_values',alts,True)
    except _Limit as e:return finish('unresolved',str(e))
    except (ValueError,TypeError,KeyError,AttributeError,StaleSnapshot) as e:return finish('refused',str(e))
