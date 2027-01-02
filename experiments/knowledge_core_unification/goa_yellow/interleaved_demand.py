"""Incremental guard activation with already reached product states.

Unlike the fixed wait-all demand planner, an entirely closed/authorized
guard (or unguarded path) may activate immediately. Other guards remain
pending and prevent positive plan closure. Newly activated path children
wake only their own previously reached product states, not all prior
prefixes. Closed contradictions may stop early; the final independent full
proof is still the sole semantic authority.
"""
from collections import deque
from dataclasses import dataclass

from .demand_engine import ProductDemand,DemandCost,DemandStep,DemandDelta,_Limit
from .path_extraction import PlanLimits


@dataclass(frozen=True)
class InterleavedCost(DemandCost):
    activation_wakes:int=0
    scheduled_transitions:int=0


class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.c={k:0 for k in vars(InterleavedCost())};self.used=0
    def charge(self,key,n=1):
        if self.used+n>self.cap:
            raise _Limit("demand_work_budget")
        self.c[key]+=n;self.used+=n


class InterleavedDemand(ProductDemand):
    """Same bounded current-view API and delta interface as ProductDemand."""
    def __init__(self,plan,**kwargs):
        super().__init__(plan,**kwargs)
        self._guards={}
        self._body={}
        self._guard_meta={}
        self._body_meta={}
        self._phase_by_key={}
        self._active=set()
        self._guard_initialized=False
        self._node_prefix=[()]
        self._node_subjects=[{}]
        self._possible_extensions=set()
        self._declared_remaining={}
        self._scheduled=set()
        self._transitions=deque()
        self._reached_count=0

    def _set_pending(self,key,phase,count,meta,m):
        old=(self._phase_by_key.get(key),self._pending.get(key),self._priority_meta.get(key,(0,0)))
        if old==(phase,count,meta):
            return
        if self._emit_deltas:
            m.charge("delta_events")
            self._deltas.append(DemandDelta("upsert",key,phase,count,*meta))
            self._priority_meta[key]=meta
        self._pending[key]=count
        self._phase_by_key[key]=phase

    def _clear(self,key,m):
        if key not in self._pending:
            return
        if self._emit_deltas:
            m.charge("delta_events")
            self._deltas.append(DemandDelta("remove",key,self._phase_by_key[key],
                                            self._pending[key],*self._priority_meta.get(key,(0,0))))
        self._pending.pop(key)
        self._phase_by_key.pop(key,None)
        self._priority_meta.pop(key,None)

    def _refresh(self,key,m):
        ng=len(self._guards.get(key,()))
        nb=len(self._body.get(key,()))
        if not ng and not nb:
            self._clear(key,m)
            return
        phase="guards" if ng else "body"
        if self._emit_deltas:
            parts=[]
            if ng:parts.append(self._guard_meta[key])
            if nb:parts.append(self._body_meta[key])
            meta=(min(x[0] for x in parts),max(x[1] for x in parts))
        else:
            meta=(0,0)
        self._set_pending(key,phase,ng+nb,meta,m)

    def _schedule(self,predicate,child,subject,m):
        key=child,subject
        if key in self._scheduled:
            return
        if len(self._scheduled)>=self.limits.max_states:
            raise _Limit("demand_transition_budget")
        m.charge("scheduled_transitions")
        self._scheduled.add(key)
        self._transitions.append((predicate,child,subject))

    def _reach(self,node,subject,m):
        if subject in self._node_subjects[node]:
            return
        if self._reached_count>=self.limits.max_states:
            raise _Limit("demand_state_budget")
        m.charge("product_states")
        self._reached_count+=1
        self._node_subjects[node][subject]=None
        for pred,child in self._trie[node].items():
            self._schedule(pred,child,subject,m)

    def _activate(self,path,m):
        if path.id in self._active:
            return
        self._active.add(path.id)
        node=0
        for predicate in path.chain:
            m.charge("compile_steps")
            if predicate not in self._trie[node]:
                child=len(self._trie)
                self._trie[node][predicate]=child
                self._trie.append({})
                self._node_prefix.append(self._node_prefix[node]+(predicate,))
                self._node_subjects.append({})
                # A genuinely new child needs transitions from only the
                # already reached frontier of its parent. Existing children
                # and closed prefixes are never replayed.
                for subject in self._node_subjects[node]:
                    m.charge("activation_wakes")
                    self._schedule(predicate,child,subject,m)
            node=self._trie[node][predicate]

    def _guard(self,path,slot,m):
        m.charge("guard_checks")
        if slot.status=="conflict":
            self._conflict=True;self._conflict_slot=(slot.subject,slot.predicate)
            return
        m.charge("row_targets",len(slot.edge_ids))
        if slot.status=="observed" and any(self._edges[eid].object==path.guard[1]
                                          for eid in slot.edge_ids):
            self._activate(path,m)
        # Missing or observed mismatched guard never activates a path. Missing
        # is still epistemic unknown, not an observed negative.

    def _apply_interleaved(self,child,slot,m):
        if slot.status=="conflict":
            self._conflict=True;self._conflict_slot=(slot.subject,slot.predicate);return
        if slot.status!="observed":
            return
        # A currently terminal active prefix may later receive a child from
        # a guard-authorized longer path. Retain its exact frontier iff the
        # declared topology admits a longer path. No final-only endpoint
        # state or hidden topology is needed to discover demand slots.
        if self._node_prefix[child] not in self._possible_extensions:
            return
        for eid in slot.edge_ids:
            m.charge("row_targets")
            self._reach(child,self._edges[eid].object,m)

    def _initialize_guards(self,m):
        # Only bounded declared path shape, not HKB facts. The possible
        # extension set tells whether a terminal frontier can become internal.
        for p in self.plan.paths:
            for i in range(len(p.chain)):
                m.charge("compile_steps")
                self._possible_extensions.add(p.chain[:i])
            if self._emit_deltas:
                for i in range(1,len(p.chain)+1):
                    m.charge("agenda_metadata")
                    prefix=p.chain[:i];rem=len(p.chain)-i
                    self._declared_remaining[prefix]=min(self._declared_remaining.get(prefix,rem),rem)
        self._reach(0,self.plan.subject,m)
        for p in self.plan.paths:
            if p.guard is None:
                m.charge("guard_checks")
                self._activate(p,m)
                continue
            key=self.plan.subject,p.guard[0]
            slot=self._slot(key)
            if slot is not None:
                self._guard(p,slot,m)
                if self._conflict:return
                continue
            m.charge("guard_checks")
            self._guards.setdefault(key,[]).append(p)
            if self._emit_deltas:
                m.charge("agenda_metadata")
                old=self._guard_meta.get(key,(len(p.chain),0))
                self._guard_meta[key]=(min(old[0],len(p.chain)),0)
            self._refresh(key,m)
        self._guard_initialized=True

    def advance(self,view,cap,*,requested=(),previous_view=None):
        if (type(cap) is not int or cap<0 or type(requested) is not tuple or
                len(requested)>self.limits.max_states or
                any(type(k) is not tuple or len(k)!=2 or not all(type(x) is str for x in k)
                    for k in requested)):
            raise ValueError("invalid bounded interleaved demand request")
        m=_Meter(cap)
        def finish(status):
            return DemandStep(tuple(self._pending) if self._materialize_pending else (),
                              self._closed,self._conflict,status,InterleavedCost(**m.c),
                              pending_count=len(self._pending),conflict_slot=self._conflict_slot)
        if self._stopped:return finish("stopped")
        try:
            m.charge("request_checks",len(requested))
            if (len(set(requested))!=len(requested) or
                    (self.view is not None and not all(k in self._pending for k in requested))):
                raise ValueError("unrequested extension")
            changed=self._integrate(view,m,requested,previous_view)
            if self._conflict:return finish("decisive_conflict")
            if self._phase=="head":
                key=self.plan.subject,self.plan.head
                m.charge("transition_checks")
                head=self._slot(key)
                if head is None:
                    self._set_pending(key,"head",1,(0,0),m)
                    return finish("head_pending")
                self._clear(key,m)
                if head.status=="conflict":
                    self._conflict=True;self._conflict_slot=key;return finish("head_conflict")
                if head.status=="observed" and not self.force_rules:
                    m.charge("row_targets",len(head.edge_ids))
                    matched=self.query_object is None or any(
                        self._edges[eid].object==self.query_object for eid in head.edge_ids)
                    if matched or head.functional:
                        self._closed=True
                        return finish("direct_head_closed" if matched else "direct_head_mismatch")
                self._phase="mixed"
                self._initialize_guards(m)
                if self._conflict:return finish("guard_conflict")
            # Wake only newly closed keys. A slot may be both guard and body
            # demand; close both consumers from the same observation group.
            for key in changed:
                if key not in self._guards and key not in self._body:
                    continue
                m.charge("wake_checks")
                slot=self._slot(key)
                if slot is None:
                    continue
                guards=self._guards.pop(key,())
                body=self._body.pop(key,())
                self._guard_meta.pop(key,None);self._body_meta.pop(key,None)
                self._clear(key,m)
                for path in guards:
                    self._guard(path,slot,m)
                    if self._conflict:return finish("guard_conflict")
                for child in body:
                    m.charge("transition_checks")
                    self._apply_interleaved(child,slot,m)
                    if self._conflict:return finish("body_conflict")
            while self._transitions:
                predicate,child,subject=self._transitions.popleft()
                m.charge("transition_checks")
                key=subject,predicate
                slot=self._slot(key)
                if slot is None:
                    self._body.setdefault(key,[]).append(child)
                    if self._emit_deltas:
                        m.charge("agenda_metadata")
                        prefix=self._node_prefix[child]
                        rem=self._declared_remaining[prefix];depth=len(prefix)
                        old=self._body_meta.get(key,(rem,depth))
                        self._body_meta[key]=(min(old[0],rem),max(old[1],depth))
                    self._refresh(key,m)
                    continue
                self._apply_interleaved(child,slot,m)
                if self._conflict:return finish("body_conflict")
            if not self._pending and not self._guards and not self._body:
                self._closed=True;return finish("demand_closed")
            return finish("mixed_pending")
        except _Limit as exc:
            self._stopped=True;return finish(str(exc))
        except (ValueError,TypeError,AttributeError,KeyError):
            self._stopped=True;return finish("invalid_monotone_view")

    def pending_features(self):
        return tuple((key,self._phase_by_key[key],count) for key,count in self._pending.items())

    def pending_priority(self,key):
        if key not in self._pending:return None
        return DemandDelta("upsert",key,self._phase_by_key[key],self._pending[key],
                           *self._priority_meta.get(key,(0,0)))
