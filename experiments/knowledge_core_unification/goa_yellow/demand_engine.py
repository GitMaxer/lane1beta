"""Incremental exact product-state demand planner over immutable local slots.

This module requests evidence; it does not produce semantic proofs or write
knowledge. A closed prefix transition is processed once. An unresolved
transition waits on its exact (subject,predicate) slot; newly closed slots
wake only those states. Multiple paths share a prefix trie after guards are
closed. Final semantic proof is always a separate full replay.
"""
from collections import deque
from dataclasses import dataclass
from .extraction import GraphView, _name
from .path_extraction import PathPlan, PlanLimits


class _Limit(Exception):
    pass


@dataclass(frozen=True)
class DemandCost:
    prefix_checks: int=0
    index_edges: int=0
    index_slots: int=0
    slot_refs_checked: int=0
    guard_checks: int=0
    compile_steps: int=0
    product_states: int=0
    transition_checks: int=0
    wake_checks: int=0
    row_targets: int=0
    delta_events: int=0
    agenda_metadata: int=0
    request_checks: int=0

    @property
    def work_units(self):
        return sum(vars(self).values())


@dataclass(frozen=True)
class DemandStep:
    pending: tuple[tuple[str,str],...]
    closed: bool
    conflict: bool
    status: str
    cost: DemandCost
    execution_permitted: bool=False
    pending_count: int=0
    conflict_slot: tuple[str,str] | None=None


@dataclass(frozen=True)
class DemandDelta:
    kind: str  # upsert | remove
    key: tuple[str,str]
    phase: str
    waiting_count: int
    min_remaining_hops: int=0  # after the pending body slot
    max_depth: int=0           # deepest waiting body prefix incl slot


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.c={k:0 for k in vars(DemandCost())};self.used=0
    def charge(self,key,n=1):
        if self.used+n>self.cap:
            raise _Limit("demand_work_budget")
        self.c[key]+=n;self.used+=n


class ProductDemand:
    """One authorized finite path plan, one monotonic current local view.

    This engine never touches the owner Map. A trusted external reader must
    independently verify current slot closure and atomically admit extension
    groups. The update also checks monotonic old refs/closed slots and the
    requested footprint. Product states deduplicate by trie position and
    actual subject, valid for reachability (not witness provenance).
    """
    def __init__(self,plan:PathPlan,*,limits:PlanLimits=PlanLimits(),force_rules:bool=True,
                 emit_deltas:bool=False,query_object:str|None=None,
                 max_edges:int=4096,max_slots:int=4096,materialize_pending:bool=True,
                 trusted_updates:bool=False):
        if (not isinstance(plan,PathPlan) or not isinstance(limits,PlanLimits) or
                type(force_rules) is not bool or type(emit_deltas) is not bool or
                type(materialize_pending) is not bool or type(trusted_updates) is not bool or
                (query_object is not None and not _name(query_object)) or
                type(max_edges) is not int or not 0<=max_edges<=4096 or
                type(max_slots) is not int or not 0<=max_slots<=4096 or
                len(plan.paths)>limits.max_paths or
                any(len(p.chain)>limits.max_path_length for p in plan.paths)):
            raise ValueError("invalid bounded demand plan")
        self.plan=plan;self.limits=limits;self.force_rules=force_rules
        self.query_object=query_object;self.max_edges=max_edges;self.max_slots=max_slots
        self.view=None
        self._slots={};self._edges={};self._positions={}
        self._phase="head"
        self._trie=[{}]
        self._queue=deque()
        self._seen=set()
        self._waiting={} # slot -> list(child trie node, subject)
        self._pending={} # insertion-preserving exact requested slots
        self._conflict=False;self._conflict_slot=None;self._closed=False;self._stopped=False
        self._guard_waiting=list(plan.paths);self._active_ids=set();self._ntransitions=0
        self._emit_deltas=emit_deltas;self._deltas=[]
        self._materialize_pending=materialize_pending;self._trusted_updates=trusted_updates
        self._priority_meta={};self._node_depth=[0];self._terminal=set();self._min_remaining=[]

    def _stamp(self,v):
        return v.owner,v.generation,v.context,v.scope_version

    def _slot(self,key):
        s=self._slots.get(key)
        return s if s is not None and s.status!="truncated" else None

    def _integrate(self,v,m,requested,previous_view):
        requested_set=frozenset(requested)
        if (not isinstance(v,GraphView) or type(v.edges) is not tuple or
                type(v.slots) is not tuple or len(v.edges)>self.max_edges or
                len(v.slots)>self.max_slots):
            raise ValueError("bounded GraphView required")
        p=self.plan
        if ((v.owner,v.generation,v.context)!=(p.owner,p.generation,p.context) or
                (p.expected_scope_version is not None and v.scope_version!=p.expected_scope_version) or
                v.roles!=p.roles or len(v.seeds)!=1 or v.seeds[0].subject!=p.subject):
            raise ValueError("foreign demand view")
        if self.view is v:
            return ()
        if self.view is not None:
            if self._stamp(v)!=self._stamp(self.view):
                raise ValueError("stale demand view")
            old_edges=self.view.edges
            if len(v.edges)<len(old_edges) or len(v.slots)<len(self.view.slots):
                raise ValueError("old row/slot removed")
            added_edges=v.edges[len(old_edges):]
            if self._trusted_updates:
                # The actual trusted extenders preserve old closed slots and
                # append new rows/slots, replacing only targeted truncations.
                # This fast path is strictly for same-process runner outputs,
                # not an externally supplied monotonicity claim.
                if previous_view is not self.view:
                    raise ValueError("trusted extender prior view identity required")
                appended=v.slots[len(self.view.slots):]
                m.charge("prefix_checks",len(requested)+len(appended))
                changed=[]
                for key in requested:
                    pos=self._positions.get(key)
                    if pos is None:
                        continue
                    old=self._slots[key];new=v.slots[pos]
                    if (new.subject,new.predicate)!=key or (old.status!="truncated" and new!=old):
                        raise ValueError("targeted old closed slot changed")
                    if new!=old:
                        changed.append(new)
                for s in appended:
                    if (s.subject,s.predicate) in self._positions:
                        raise ValueError("duplicate appended slot")
                changed.extend(appended)
            else:
                # General untrusted update: independently compare the entire
                # old edge prefix and closed-slot identities.
                m.charge("prefix_checks",len(old_edges)+len(self.view.slots))
                if v.edges[:len(old_edges)]!=old_edges:
                    raise ValueError("old edge changed")
                new_slots={(s.subject,s.predicate):s for s in v.slots}
                if len(new_slots)!=len(v.slots):
                    raise ValueError("duplicate demand slot")
                for old in self.view.slots:
                    k=old.subject,old.predicate
                    if k not in new_slots or (old.status!="truncated" and new_slots[k]!=old):
                        raise ValueError("old closed slot changed")
                changed=[s for k,s in new_slots.items() if self._slots.get(k)!=s]
            if (len({(s.subject,s.predicate) for s in changed})!=len(changed) or
                    any((s.subject,s.predicate) not in requested_set for s in changed)):
                raise ValueError("unrequested slot extension")
        else:
            added_edges=v.edges
            changed=list(v.slots)
            if (len({(s.subject,s.predicate) for s in changed})!=len(changed) or
                    any((s.subject,s.predicate)!=(p.subject,p.head) for s in changed)):
                raise ValueError("initial demand view must be head-only")
        # Build/validate only delta entries. Full proof/independent current
        # validation remains mandatory; no current provenance claimed here.
        m.charge("index_edges",len(added_edges))
        m.charge("index_slots",len(changed))
        m.charge("slot_refs_checked",sum(len(s.edge_ids) for s in changed))
        added={}
        for e in added_edges:
            if e.id in self._edges or e.id in added:
                raise ValueError("duplicate delta edge")
            if e.version!=v.generation or e.scope_version!=v.scope_version or e.context!=v.context:
                raise ValueError("stale delta edge")
            added[e.id]=e
        referenced=set()
        for s in changed:
            if s.status not in ("observed","missing","conflict","truncated"):
                raise ValueError("invalid delta status")
            if s.status in ("missing","truncated") and s.edge_ids:
                raise ValueError("partial/false missing slot")
            vals=set()
            for eid in s.edge_ids:
                e=added.get(eid,self._edges.get(eid))
                if (e is None or eid in referenced or (e.subject,e.predicate)!=(s.subject,s.predicate)
                        or e.functional!=s.functional):
                    raise ValueError("delta provenance mismatch")
                referenced.add(eid);vals.add(e.object)
            if s.status=="observed" and (not vals or (s.functional and len(vals)>1)):
                raise ValueError("false observed slot")
            if s.status=="conflict" and (not s.functional or len(vals)<=1):
                raise ValueError("false conflict slot")
        if not set(added)<=referenced:
            raise ValueError("unreferenced delta edge")
        self._edges.update(added)
        self._slots.update(((s.subject,s.predicate),s) for s in changed)
        if self.view is None:
            self._positions={(s.subject,s.predicate):i for i,s in enumerate(v.slots)}
        elif self._trusted_updates:
            for i,s in enumerate(v.slots[len(self.view.slots):],len(self.view.slots)):
                self._positions[s.subject,s.predicate]=i
        else:
            # General updates may reorder slots, so rebuild the local position
            # map while already checking the complete slot collection.
            self._positions={(s.subject,s.predicate):i for i,s in enumerate(v.slots)}
        self.view=v
        return tuple((s.subject,s.predicate) for s in changed)

    def _need(self,key,m,count=None,priority=None):
        count=len(self._waiting.get(key,())) if count is None else count
        old=self._pending.get(key)
        prior=self._priority_meta.get(key,(0,0))
        meta=prior if priority is None else priority
        if old is not None and old==count and prior==meta:
            return
        if self._emit_deltas:
            m.charge("delta_events")
            self._deltas.append(DemandDelta("upsert",key,self._phase,count,*meta))
            self._priority_meta[key]=meta
        self._pending[key]=count

    def _remove_need(self,key,m):
        if key not in self._pending:
            return
        if self._emit_deltas:
            m.charge("delta_events")
            meta=self._priority_meta.pop(key,(0,0))
            self._deltas.append(DemandDelta("remove",key,self._phase,self._pending[key],*meta))
        self._pending.pop(key)

    def _enqueue(self,node,subject,m):
        state=node,subject
        if state not in self._seen:
            if len(self._seen)>=self.limits.max_states:
                raise _Limit("demand_state_budget")
            m.charge("product_states")
            self._seen.add(state);self._queue.append(state)

    def _apply(self,child,slot,m):
        if slot.status=="conflict":
            self._conflict=True;self._conflict_slot=(slot.subject,slot.predicate)
            return
        if slot.status!="observed" or not self._trie[child]:
            return
        for eid in slot.edge_ids:
            m.charge("row_targets")
            self._enqueue(child,self._edges[eid].object,m)

    def advance(self,view:GraphView,cap:int,*,requested:tuple[tuple[str,str],...]=(),
                previous_view:GraphView|None=None):
        """Process new current closures and return only still-needed slots."""
        if (type(cap) is not int or cap<0 or type(requested) is not tuple or
                len(requested)>self.limits.max_states or
                any(type(k) is not tuple or len(k)!=2 or not all(map(_name,k)) for k in requested)):
            raise ValueError("bounded demand budget and target tuple required")
        m=_Meter(cap)
        def finish(status):
            return DemandStep(tuple(self._pending) if self._materialize_pending else (),
                              self._closed,self._conflict,status,DemandCost(**m.c),
                              pending_count=len(self._pending),conflict_slot=self._conflict_slot)
        if self._stopped:
            return finish("stopped")
        try:
            m.charge("request_checks",len(requested))
            if (len(set(requested))!=len(requested) or
                    (self.view is not None and not all(k in self._pending for k in requested))):
                raise ValueError("extension not requested by demand engine")
            changed=self._integrate(view,m,requested,previous_view)
            if self._conflict:
                return finish("decisive_conflict")
            if self._phase=="head":
                key=self.plan.subject,self.plan.head
                m.charge("transition_checks")
                head=self._slot(key)
                if head is None:
                    self._need(key,m,1);return finish("head_pending")
                self._remove_need(key,m)
                if head.status=="conflict":
                    self._conflict=True;self._conflict_slot=key;return finish("head_conflict")
                if head.status=="observed" and not self.force_rules:
                    m.charge("row_targets",len(head.edge_ids))
                    matched=self.query_object is None or any(
                        self._edges[eid].object==self.query_object for eid in head.edge_ids)
                    if matched or head.functional:
                        self._closed=True
                        return finish("direct_head_closed" if matched else "direct_head_mismatch")
                self._phase="guards"
            if self._phase=="guards":
                # All guards resolved before activating body paths. A missing
                # guard is open-world unknown, not a negative fact.
                waiting=[];waiting_counts={};waiting_meta={}
                # Closed guard decisions are immutable; only unresolved
                # declarations remain in this small waiting list next round.
                for p in self._guard_waiting:
                    m.charge("guard_checks")
                    if p.guard:
                        key=self.plan.subject,p.guard[0]
                        g=self._slot(key)
                        if g is None:
                            waiting_counts[key]=waiting_counts.get(key,0)+1
                            if self._emit_deltas:
                                m.charge("agenda_metadata")
                                old=waiting_meta.get(key,(len(p.chain),0))
                                waiting_meta[key]=(min(old[0],len(p.chain)),0)
                            waiting.append(p);continue
                        self._remove_need(key,m)
                        if g.status=="conflict":
                            self._conflict=True;self._conflict_slot=key;return finish("guard_conflict")
                        m.charge("row_targets",len(g.edge_ids))
                        if g.status!="observed" or not any(self._edges[e].object==p.guard[1]
                                                            for e in g.edge_ids):
                            continue
                    self._active_ids.add(p.id)
                self._guard_waiting=waiting
                for key,count in waiting_counts.items():
                    self._need(key,m,count,waiting_meta.get(key))
                if waiting:
                    return finish("guard_pending")
                # Compile the fixed active paths once; later extensions never
                # revisit guard activation or this trie construction.
                for p in self.plan.paths:
                    if p.id not in self._active_ids:
                        continue
                    node=0
                    for pred in p.chain:
                        m.charge("compile_steps")
                        if pred not in self._trie[node]:
                            self._trie[node][pred]=len(self._trie)
                            self._trie.append({})
                            if self._emit_deltas:
                                m.charge("agenda_metadata")
                                self._node_depth.append(self._node_depth[node]+1)
                        node=self._trie[node][pred]
                    if self._emit_deltas:
                        m.charge("agenda_metadata")
                        self._terminal.add(node)
                if self._emit_deltas:
                    self._min_remaining=[0]*len(self._trie)
                    for node in range(len(self._trie)-1,-1,-1):
                        m.charge("agenda_metadata",1+len(self._trie[node]))
                        if node not in self._terminal and self._trie[node]:
                            self._min_remaining[node]=1+min(self._min_remaining[ch]
                                                           for ch in self._trie[node].values())
                self._phase="body"
                self._enqueue(0,self.plan.subject,m)
            if self._phase=="body":
                # Revisit only waiting transitions whose exact slot has closed.
                for key in changed:
                    if key not in self._waiting:
                        continue
                    m.charge("wake_checks")
                    slot=self._slot(key)
                    if slot is None:
                        continue
                    waiting=self._waiting.pop(key)
                    self._remove_need(key,m)
                    for child in waiting:
                        m.charge("transition_checks")
                        self._apply(child,slot,m)
                        if self._conflict:return finish("body_conflict")
                while self._queue:
                    node,subject=self._queue.popleft()
                    for pred,child in self._trie[node].items():
                        if self._ntransitions>=self.limits.max_states:
                            raise _Limit("demand_transition_budget")
                        self._ntransitions+=1
                        m.charge("transition_checks")
                        key=subject,pred
                        slot=self._slot(key)
                        if slot is None:
                            self._waiting.setdefault(key,[]).append(child)
                            meta=None
                            if self._emit_deltas:
                                m.charge("agenda_metadata")
                                rem,depth=self._min_remaining[child],self._node_depth[child]
                                old=self._priority_meta.get(key,(rem,depth))
                                meta=(min(old[0],rem),max(old[1],depth))
                            self._need(key,m,priority=meta)
                            continue
                        self._apply(child,slot,m)
                        if self._conflict:return finish("body_conflict")
                if not self._pending and not self._waiting:
                    self._closed=True;self._phase="closed"
                    return finish("demand_closed")
                return finish("body_pending")
            return finish("demand_closed" if self._closed else "deferred")
        except _Limit as exc:
            self._stopped=True
            return finish(str(exc))
        except (ValueError,TypeError,AttributeError,KeyError):
            self._stopped=True
            return finish("invalid_monotone_view")

    def pending_features(self):
        """Read-only bounded observable priority inputs; no graph lookups.

        Consumer should charge one local feature read per returned slot.
        Fields are (key, phase, waiting_product_state_count).
        """
        return tuple((key,self._phase,count) for key,count in self._pending.items())

    def drain_pending_deltas(self):
        """Already metered incremental priority events; no full pending scan."""
        out=tuple(self._deltas)
        self._deltas.clear()
        return out

    def is_pending(self,key):
        """Expected O(1) bounded membership; caller charges a validation unit."""
        return key in self._pending

    def pending_priority(self,key):
        """Return one current priority record for a failed-pop reinsertion."""
        if key not in self._pending:
            return None
        return DemandDelta("upsert",key,self._phase,self._pending[key],
                           *self._priority_meta.get(key,(0,0)))
