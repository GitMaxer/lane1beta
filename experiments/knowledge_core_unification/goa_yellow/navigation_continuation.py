"""Bounded same-query navigation score/verified-slot continuation.

Trusted same-process pinned immutable HKB Map and immutable owner-supplied
NavigationIntent/Batch. No persistent geometry, serialized resume, identity
claim, HKB write or execution permission. Partial outputs are alternatives
only. Complete output additionally undergoes fresh independent combined-view
verification; all candidate records in the authorized batch must be scanned.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from math import fsum
try:
    from .navigation_read import NavigationIntent,NavigationRead,CandidateEvidence
    from .extraction import (NavigationBatch,NavigationSeed,SeedHit,GraphView,SlotEvidence,
                            ExtractionCost,ExtractionBudget,verify_current_view,_vector,_edge,_slot_status,_name)
    from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
except ImportError:
    from nav_snapshot.navigation_read import NavigationIntent,NavigationRead,CandidateEvidence
    from nav_snapshot.extraction import (NavigationBatch,NavigationSeed,SeedHit,GraphView,SlotEvidence,
                            ExtractionCost,ExtractionBudget,verify_current_view,_vector,_edge,_slot_status,_name)
    from nav_snapshot.hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current

@dataclass(frozen=True)
class ContinuationCost:
    identity:int=0
    normalized_coordinates:int=0
    candidate_reads:int=0
    candidate_index:int=0
    ranking_checks:int=0
    schema:int=0
    slot_reads:int=0
    slot_rows:int=0
    cache_checks:int=0
    cache_updates:int=0
    verification:int=0
    interpretation:int=0
    @property
    def work_units(self):return sum(vars(self).values())

@dataclass(frozen=True)
class NavigationStep:
    read:NavigationRead
    cost:ContinuationCost
    total_work:int
    scanned:int
    total_scores:int
    new_slots:int
    reused_slots:int
    cached_slots:int
    complete_batch_verified:bool
    @property
    def work_units(self):return self.cost.work_units

@dataclass(frozen=True)
class _Closed:
    slot:SlotEvidence|None
    edges:tuple
    status:str
    reason:str
    values:tuple
    source_ids:tuple

class _Meter:
    def __init__(self,cap):self.cap=cap;self.c={k:0 for k in vars(ContinuationCost())};self.used=0
    def charge(self,key,n=1):
        if self.used+n>self.cap:return False
        self.c[key]+=n;self.used+=n;return True
    @property
    def remaining(self):return self.cap-self.used

class NavigationContinuation:
    """A local nonserializable query session; caller retains sole owner authority."""
    def __init__(self,binding,world,intent,navigation,*,token,total_budget):
        if type(total_budget) is not int or total_budget<0:raise ValueError('explicit total cap')
        if type(intent) is not NavigationIntent or type(navigation) is not NavigationBatch or token is None:
            raise ValueError('immutable navigation intent/batch and query token required')
        self._binding=binding;self._world=world;self._intent=intent;self._nav=navigation;self._token=token
        self._q=intent.request;self._candidates=navigation.candidates;self._cue=self._q.cue
        if len(self._q.active_zones)>256:raise ValueError('bounded active-zone declaration required')
        self._intent_stamp=(intent.source_group,intent.object,intent.max_candidates,intent.max_seeds)
        self._request_stamp=(self._q.roles,self._q.depth,self._q.active_zones,self._q.min_score,
                             self._q.expected_scope_version,self._q.domain_dispatch,self._q.subjects)
        self._active=None
        self._generation=self._q.generation;self._scope=world.scope_versions.get(self._q.context,'')
        self._owner=self._q.owner;self._context=self._q.context
        self._budget=total_budget;self._used=0;self._closed=False;self._cursor=0
        self._normalized=None;self._pending=None;self._hits=[];self._seen=set();self._invalid=False
        self._role=None;self._cache={};self._cache_rows=0;self._scores=0

    def _identity(self,world,intent,nav,token):
        if self._closed:return 'closed_session'
        if token is not self._token or intent is not self._intent or nav is not self._nav:
            return 'foreign_query'
        b=self._binding;q=self._q
        if (world is not self._world or not isinstance(b,HKBReadBinding) or b.source_sha256!=PINNED_CORE_SHA256
                or type(world) is not b.map_type or not _binding_current(b)
                or world.version!=self._generation or world.scope_versions.get(self._context,'')!=self._scope
                or q.expected_scope_version is not None and q.expected_scope_version!=self._scope
                or intent.request is not q or q.cue is not self._cue or nav.candidates is not self._candidates
                or (intent.source_group,intent.object,intent.max_candidates,intent.max_seeds)!=self._intent_stamp
                or (q.roles,q.depth,q.active_zones,q.min_score,q.expected_scope_version,q.domain_dispatch,q.subjects)!=self._request_stamp
                or (q.owner,q.generation,q.context)!=(self._owner,self._generation,self._context)
                or (nav.owner,nav.generation,nav.context)!=(self._owner,self._generation,self._context)):
            self._closed=True;return 'stale_or_unbound_owner'
        if type(nav.candidates) is not tuple:return 'malformed_batch'
        return None

    @staticmethod
    def _rank(h):return (-h.score,h.subject,h.zone)

    def _scan(self,m,limit,scan_cap):
        # A paid pending record/score survives a cap cut, no read or
        # normalization replay. No uncharged inspection beyond admitted prefix.
        start=m.used;stop=min(limit,self._intent.max_candidates,len(self._candidates))
        def pay(k,n=1):return m.used-start+n<=scan_cap and m.charge(k,n)
        if self._normalized is None:
            if not pay('normalized_coordinates',64):return
            self._normalized=_vector(self._cue)
        if self._active is None:
            if not pay('candidate_index',len(self._q.active_zones)):return
            self._active=frozenset(self._q.active_zones)
        active=self._active
        while self._cursor<stop:
            if self._pending is None:
                if not pay('candidate_reads'):return
                cand=self._candidates[self._cursor]
                if (not isinstance(cand,NavigationSeed) or not _name(cand.subject) or type(cand.zone) is not int or cand.zone<0):
                    self._invalid=True;self._cursor+=1;continue
                if active and cand.zone not in active:self._cursor+=1;continue
                if self._world.entities.get(cand.subject) is None:
                    self._invalid=True;self._cursor+=1;continue
                self._pending=(cand,None)
            cand,hit=self._pending
            if hit is None:
                if not pay('normalized_coordinates',64):return
                try:vec=_vector(cand.vector)
                except ValueError:
                    self._invalid=True;self._pending=None;self._cursor+=1;continue
                score=max(-1.,min(1.,fsum(a*b for a,b in zip(self._normalized,vec))));self._scores+=1
                if score<self._q.min_score:
                    self._pending=None;self._cursor+=1;continue
                hit=SeedHit(cand.subject,cand.zone,score);self._pending=(cand,hit)
            need=len(self._hits)+1
            if m.used-start+need>scan_cap or m.remaining<need:return
            m.charge('ranking_checks',len(self._hits));m.charge('candidate_index')
            self._seen.add(hit.subject)
            insert=0;dup=None
            for i,old in enumerate(self._hits):
                if old.subject==hit.subject:dup=i
                if self._rank(old)<self._rank(hit):insert+=1
            if dup is None or self._rank(hit)<self._rank(self._hits[dup]):
                if dup is not None:self._hits.pop(dup)
                self._hits.insert(insert,hit)
                if len(self._hits)>self._intent.max_seeds:self._hits.pop()
            self._pending=None;self._cursor+=1

    def _shape(self,cap,seeds=16):
        return ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=seeds,max_roles=1,
                                max_role_checks=cap,max_lookups=cap,max_rows=min(256,cap),
                                max_edges=min(256,cap),max_nodes=min(128,cap+1))

    def _close(self,m,hit):
        # Single typed depth-one closure, then independent existing verifier.
        # A truncated/failed acquisition is NEVER cached.
        if self._role is None:
            if not m.charge('schema'):return None
            self._role=self._world.schema.get(self._q.roles[0])
            if self._role is None:raise ValueError('unknown declared role')
        if not m.charge('cache_checks'):return None
        role=self._role;subject=hit.subject;pred=self._q.roles[0]
        if self._world.entities.get(subject)!=role.domain:
            # No typed slot is reachable; this is unresolved, not absence.
            if not m.charge('cache_updates'):return None
            return _Closed(None,(),'unresolved','slot_not_closed',(),())
        if not m.charge('slot_reads'):return None
        rows=self._world.lookup(self._context,subject,pred)
        if type(rows) is not tuple:raise ValueError('nonimmutable HKB slot')
        n=len(rows)
        if n>256-self._cache_rows:return None
        # Conservative reserve for independent one-slot verifier + interpretation.
        # No partial rows or positive claim if not enough work.
        if m.remaining<4*n+10:return None
        m.charge('slot_rows',n)
        edges=tuple(_edge(self._world,r,subject,pred,self._context,self._scope,role) for r in rows)
        if any(a.id>=b.id for a,b in zip(edges,edges[1:])):raise ValueError('noncanonical current slot')
        slot=SlotEvidence(subject,pred,role.functional,_slot_status(edges,role.functional),tuple(e.id for e in edges))
        view=GraphView(self._owner,self._generation,self._context,self._scope,edges,(slot,),False,
                       'query_local_slot',seeds=(hit,),roles=self._q.roles,depth=1,
                       domain_dispatch=self._q.domain_dispatch)
        vr=verify_current_view(self._world,view,self._shape(m.remaining,1),owner=self._owner)
        assert m.charge('verification',vr.work_units)
        if not vr.ok:return None
        if not m.charge('interpretation',n+1):return None
        matching=tuple(e for e in edges if self._intent.source_group is None or e.source==self._intent.source_group)
        subset=tuple(e for e in matching if self._intent.object is None or e.object==self._intent.object)
        vals=tuple(sorted({e.object for e in subset}))
        if slot.status=='conflict':status,why='conflict','functional_clash'
        elif slot.status=='missing':status,why='unresolved','open_world_missing'
        elif not matching:status,why='unresolved','requested_source_not_observed'
        elif not subset:status,why='unresolved','requested_object_not_observed'
        else:status,why='observed_alternative','current_closed_slot'
        if not m.charge('cache_updates'):return None
        return _Closed(slot,edges,status,why,vals if status=='observed_alternative' else (),tuple(e.id for e in matching))

    def advance(self,world,intent,navigation,*,token,budget,candidate_limit,seed_limit):
        if any(type(x) is not int or x<0 for x in (budget,candidate_limit,seed_limit)):
            raise ValueError('nonnegative continuation limits')
        if candidate_limit<self._cursor or candidate_limit>self._intent.max_candidates or not 1<=seed_limit<=self._intent.max_seeds:
            raise ValueError('continuation exceeds declared bounds')
        cap=min(budget,self._budget-self._used);m=_Meter(cap);new=reused=0;alts=[];digest=None;complete=False
        def finish(status,reason,invariant=()):
            self._used+=m.used
            c=ContinuationCost(**m.c)
            # Map counters into existing NavigationRead categories.
            r=NavigationRead(self._owner,self._generation,self._context,cap,status,reason,tuple(alts),complete,
                  c.work_units-c.verification-c.interpretation,c.verification,c.interpretation,digest,tuple(invariant))
            assert r.work_units==c.work_units and self._used<=self._budget
            return NavigationStep(r,c,self._used,self._cursor,self._scores,new,reused,len(self._cache),complete)
        if not m.charge('identity',4):return finish('unresolved','work_budget')
        why=self._identity(world,intent,navigation,token)
        if why:return finish('refused',why)
        # Reserve final identity check; all other operations bounded.
        if m.remaining<4:return finish('unresolved','work_budget')
        m.cap-=4
        self._scan(m,candidate_limit,(m.remaining*2)//3)
        selected=self._hits[:seed_limit]
        # Evict only non-top candidates. Cache bounded by declared max seeds
        # and 256 total rows. No persistent owner index.
        ranked=set()
        if m.charge('cache_checks',len(self._hits)):ranked={h.subject for h in self._hits}
        for subject in tuple(self._cache) if ranked else ():
            if not m.charge('cache_checks'):break
            if subject not in ranked:
                if not m.charge('cache_updates'):break
                self._cache_rows-=len(self._cache.pop(subject).edges)
        selected_closed=[]
        for hit in selected:
            if not m.charge('cache_checks'):break
            c=self._cache.get(hit.subject)
            if c is None:
                if len(self._cache)<self._intent.max_seeds:
                    c=self._close(m,hit)
                    if c is not None:
                        self._cache[hit.subject]=c;self._cache_rows+=len(c.edges);new+=1
                if c is None:
                    if not m.charge('interpretation'):break
                    alts.append(CandidateEvidence(hit.subject,hit.zone,hit.score,'unresolved','slot_not_closed',(),(),()))
                    continue
            else:reused+=1
            if not m.charge('interpretation'):break
            alts.append(CandidateEvidence(hit.subject,hit.zone,hit.score,c.status,c.reason,c.values,c.edges,c.source_ids))
            selected_closed.append((hit,c))
        full_scan=self._cursor==len(self._candidates) and self._pending is None
        if (full_scan and not self._invalid and len(self._seen)<=seed_limit and len(selected_closed)==len(selected)
                and selected and len(selected)==len(self._seen)):
            # Full batch claim requires newly independent current combined-view
            # verifier, never just cache hit count/score agreement.
            n_edges=sum(len(c.edges) for _,c in selected_closed)
            n_slots=sum(c.slot is not None for _,c in selected_closed)
            if m.charge('interpretation',n_edges+n_slots+len(selected)):
                edges=tuple(e for _,c in selected_closed for e in c.edges)
                slots=tuple(c.slot for _,c in selected_closed if c.slot is not None)
                view=GraphView(self._owner,self._generation,self._context,self._scope,edges,slots,True,'complete',
                     tuple(h for h,_ in selected_closed),self._q.roles,1,domain_dispatch=self._q.domain_dispatch)
                vr=verify_current_view(world,view,self._shape(m.remaining),owner=self._owner)
                assert m.charge('verification',vr.work_units)
                if vr.ok:complete=True;digest=view.view_digest
        m.cap+=4;assert m.charge('identity',4)
        why=self._identity(world,intent,navigation,token)
        if why:
            alts.clear();complete=False;digest=None;return finish('refused',why)
        if not alts:return finish('unresolved','no_qualified_navigation_candidates' if full_scan and not self._invalid else 'bounded_candidate_or_slot_truncation')
        if not complete:return finish('alternatives_incomplete','bounded_candidate_or_slot_truncation')
        if any(x.status!='observed_alternative' for x in alts):
            return finish('ambiguous_or_unresolved','at_least_one_candidate_not_resolved')
        if len(alts)==1:return finish('single_candidate_alternative','navigation_not_identity')
        first=alts[0].values
        if all(x.values==first for x in alts):return finish('invariant_over_selected','navigation_identity_remains_unknown',first)
        return finish('ambiguous','distinct_current_alternative_values')
