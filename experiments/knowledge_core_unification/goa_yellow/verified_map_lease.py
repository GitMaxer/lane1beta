"""Query-local incremental verification on an exact immutable HKB Map.

An optional same-process optimization, NOT an authentication mechanism.
A trusted HKB owner supplies the exact current Map object and its pinned code
binding. A lease is issued only after independent current-slot verification.
It cannot be resumed from a serialized hash/receipt; it retains object
identity, a query identity token and the verified local view. Revisions,
foreign query tokens, changed code or changed local receipts refuse. Final
independent revalidation is mandatory before any later proof promotion.
"""
from collections import deque
from dataclasses import dataclass, field, replace

from .extraction import (ExtractionBudget, ExtractionCost, GraphView, Verification,
                         SlotEvidence, _Meter, _edge, _name, _slot_status,
                         verify_current_view)
from .hkb_direct import HKBReadBinding, PINNED_CORE_SHA256, _binding_current


@dataclass(frozen=True, eq=False)
class QueryToken:
    request_digest: str
    _nonce: object = field(default_factory=object,repr=False,compare=False)

    def __post_init__(self):
        if not _name(self.request_digest):
            raise ValueError("explicit query identity required")


@dataclass(frozen=True)
class LeaseCost:
    identity_checks: int = 0
    role_cache_reads: int = 0
    index_slots: int = 0
    index_edges: int = 0
    distance_entries: int = 0
    target_cache_checks: int = 0
    reachability_steps: int = 0
    reservation_checks: int = 0

    @property
    def work_units(self):
        return sum(vars(self).values())


@dataclass(frozen=True)
class LeaseIssue:
    lease: object | None
    verification: Verification
    cost: LeaseCost
    status: str

    @property
    def work_units(self):
        return self.verification.work_units+self.cost.work_units


@dataclass(frozen=True)
class LeaseExtension:
    view: GraphView
    cost: ExtractionCost
    lease_cost: LeaseCost
    status: str  # extended | partial | unchanged | refused
    reason: str
    execution_permitted: bool = False

    @property
    def work_units(self):
        return self.cost.work_units+self.lease_cost.work_units


@dataclass(frozen=True)
class LeaseFinal:
    ok: bool
    reason: str
    verification: Verification
    cost: LeaseCost
    execution_permitted: bool = False

    @property
    def work_units(self):
        return self.verification.work_units+self.cost.work_units


_ISSUER=object()


def _binding_ok(binding,world):
    return (isinstance(binding,HKBReadBinding) and binding.source_sha256==PINNED_CORE_SHA256 and
            _binding_current(binding) and type(world) is binding.map_type)


def issue_verified_lease(binding, world, view: GraphView, budget: ExtractionBudget,
                         *,owner: str,token: QueryToken) -> LeaseIssue:
    """Issue only against the actual immutable owner Map, not a view digest."""
    if not isinstance(budget,ExtractionBudget):
        raise ValueError("explicit lease issue budget required")
    c={k:0 for k in vars(LeaseCost())}
    m=_Meter(budget,c)
    v=Verification(False,"not_run")
    def finish(lease,status):
        return LeaseIssue(lease,v,LeaseCost(**c),status)
    if not m.charge("identity_checks",4):
        return finish(None,"work_budget")
    if (not _binding_ok(binding,world) or not isinstance(view,GraphView) or
            not isinstance(token,QueryToken) or not _name(owner) or
            view.owner!=owner or view.generation!=world.version or
            view.scope_version!=world.scope_versions.get(view.context,"")):
        return finish(None,"invalid_identity")
    # Independent current-slot validation receives actual remaining units.
    v=verify_current_view(world,view,replace(budget,max_work_units=budget.max_work_units-m.used),
                          owner=owner)
    m.cap=budget.max_work_units-v.work_units
    if not v.ok:
        return finish(None,"initial_view_"+v.reason)
    # Query-local metadata only; no owner-wide index construction.
    setup=len(view.roles)+len(view.slots)+len(view.edges)+len(v.reached)
    if not m.can(setup):
        return finish(None,"index_work_budget")
    m.charge("role_cache_reads",len(view.roles))
    schema={r:world.schema[r] for r in view.roles}
    m.charge("index_slots",len(view.slots))
    slots={(s.subject,s.predicate):s for s in view.slots}
    m.charge("index_edges",len(view.edges))
    adjacency={}
    for e in view.edges:
        adjacency.setdefault(e.subject,[]).append(e.object)
    m.charge("distance_entries",len(v.reached))
    distances=dict(v.reached)
    lease=VerifiedMapLease(_ISSUER,binding,world,owner,token,view,budget,
                           schema,slots,adjacency,distances,v.role_checks)
    return finish(lease,"issued")


class VerifiedMapLease:
    """Single-query local state. No HKB write or native execution authority."""
    def __init__(self,issuer,binding,world,owner,token,view,total,schema,slots,adjacency,distances,initial_role_checks):
        if issuer is not _ISSUER:
            raise ValueError("lease must be issued by independent verification")
        self._binding=binding
        self._world=world
        self._owner=owner
        self._token=token
        self._view=view
        self._digest=view.view_digest
        self._generation=view.generation
        self._scope_version=view.scope_version
        self._context=view.context
        self._total=total
        self._schema=schema
        self._slots=slots
        self._edges=list(view.edges)
        self._adjacency=adjacency
        self._distances=distances
        self._closed=False
        self._closed_slots=sum(s.status!="truncated" for s in slots.values())
        self._initial_role_checks=initial_role_checks

    @property
    def view(self):
        return self._view

    def _incomplete_final_bound(self,edges,slots,closed,nodes):
        # verify_current_view on incomplete view: edge validation + reread
        # =2E; slot validation + schema lookup + local traversal =3S;
        # closed-slot lookups C; schema declaration R; seed checks; final
        # lease identity checks and independent distance comparison 2N.
        return (4+2*edges+3*slots+closed+len(self._view.roles)+
                len(self._view.seeds)+2*nodes)

    def final_work_bound(self):
        """Deterministic final logical cost for an unchanged valid local view.

        This shape-based bound is not final authority: actual independent
        final verification must still run against the same current owner.
        """
        bound=self._incomplete_final_bound(len(self._edges),len(self._slots),
                                           self._closed_slots,len(self._distances))
        if self._view.complete:
            # Complete static (unfiltered) views may check extra ill-domain
            # roles. Initial independent verification already measured exact
            # role checks; any extension converts the view to incomplete.
            bound+=self._initial_role_checks-len(self._slots)
            if self._view.domain_dispatch:
                bound+=len(self._view.roles)
        return bound

    def _identity_reason(self,world,owner,token,expected_view):
        if self._closed:
            return "lease_closed"
        if token is not self._token or owner!=self._owner:
            return "foreign_query"
        if (world is not self._world or not _binding_ok(self._binding,world) or
                world.version!=self._generation or
                world.scope_versions.get(self._context,"")!=self._scope_version):
            self._closed=True
            return "stale_owner_snapshot"
        if expected_view is not self._view:
            return "foreign_view"
        try:
            same_digest=self._view.view_digest==self._digest
        except (TypeError,ValueError,AttributeError):
            same_digest=False
        if not same_digest:
            self._closed=True
            return "mutated_verified_receipt"
        return None

    def _identity(self,world,owner,token,expected_view,meter):
        # Constant-group charge for binding, owner Map identity, token and
        # exact local view/pin checks. Bounded digest serialization is not a
        # timing/FLOP count, consistent with ordinary proof receipts.
        if not meter.charge("identity_checks",4):
            return "work_budget"
        return self._identity_reason(world,owner,token,expected_view)

    def extend(self, world, targets: tuple[tuple[str,str],...],
               budget: ExtractionBudget, *,owner: str,token: QueryToken,
               expected_view: GraphView,max_total_work_units: int | None=None,
               reserve_final: bool=False):
        """Read only new requested slots from the same trusted Map identity.

        Incremental work is metered including local reachability relaxation.
        Each slot is admitted atomically or not at all. Prior closed slots
        remain immutable; new targets become eligible on a later round.
        """
        if not isinstance(budget,ExtractionBudget) or type(reserve_final) is not bool:
            raise ValueError("explicit extension budget and reserve flag required")
        if max_total_work_units is not None:
            if type(max_total_work_units) is not int or max_total_work_units<0:
                raise ValueError("invalid combined cap")
            budget=replace(budget,max_work_units=min(budget.max_work_units,max_total_work_units))
        ek=tuple(vars(ExtractionCost()));lk=tuple(vars(LeaseCost()))
        c={k:0 for k in ek+lk};m=_Meter(budget,c)
        def finish(status,reason):
            return LeaseExtension(self._view,ExtractionCost(**{k:c[k] for k in ek}),
                                  LeaseCost(**{k:c[k] for k in lk}),status,reason)
        combined_cap=budget.max_work_units
        if reserve_final:
            try:
                held=self.final_work_bound()
            except (TypeError,ValueError,AttributeError):
                invalid=self._identity_reason(world,owner,token,expected_view)
                return finish("refused",invalid or "invalid_reserve_shape")
            # Do not consume a unit that would prevent final validation of the
            # existing view. No evidence operation occurs on this preflight;
            # still reject foreign/stale identities before reporting reserve
            # exhaustion. The ordinary sufficient-cap path checks identity
            # once, through the metered check below.
            if combined_cap<held+5:
                invalid=self._identity_reason(world,owner,token,expected_view)
                return finish("refused",invalid) if invalid else finish("partial","final_reserve_budget")
            m.cap=combined_cap-held
            m.charge("reservation_checks")
        fail=self._identity(world,owner,token,expected_view,m)
        if fail:
            return finish("refused",fail)
        if type(targets) is not tuple:
            raise ValueError("targets must be a tuple")
        reasons=set()
        seen_targets=set()
        # The old reachable set is the authority for this recurrent round.
        # Avoid copying it: record newly inserted subjects and reject them
        # as targets until the next round.
        newly_reached=set()
        changed=False
        depth=self._view.depth
        cap=min(len(targets),budget.max_role_checks)
        if len(targets)>cap:
            reasons.add("target_budget")

        def charge(key,n=1):
            if not m.charge(key,n):
                reasons.add("work_budget")
                return False
            return True

        for i in range(cap):
            if not charge("role_checks"):
                break
            key=targets[i]
            if type(key) is not tuple or len(key)!=2 or not all(map(_name,key)):
                reasons.add("malformed_target");continue
            subject,predicate=key
            if key in seen_targets:
                reasons.add("duplicate_target");continue
            seen_targets.add(key)
            if (subject not in self._distances or subject in newly_reached or
                    predicate not in self._schema):
                reasons.add("unreachable_or_undeclared_target");continue
            if not charge("target_cache_checks"):
                continue
            old=self._slots.get(key)
            if old is not None and old.status!="truncated":
                continue
            role=self._schema[predicate]
            if world.entities.get(subject)!=role.domain:
                reasons.add("ill_typed_target");continue
            if c["lookups"]>=budget.max_lookups:
                reasons.add("lookup_budget");continue
            if old is None and len(self._slots)>=min(self._total.max_lookups,
                                                    self._total.max_role_checks):
                reasons.add("total_slot_budget");continue
            if not charge("lookups"):
                continue
            rows=world.lookup(self._context,subject,predicate)
            if type(rows) is not tuple:
                raise ValueError("actual HKB Map lookup returned mutable group")
            n=len(rows)
            if n>min(budget.max_rows-c["rows_inspected"],
                     budget.max_edges-c["accepted_edges"],
                     self._total.max_edges-len(self._edges),
                     self._total.max_rows-len(self._edges)):
                c["rows_skipped_before_inspection"]+=n
                reasons.add("row_or_edge_budget");continue
            if not m.can(n):
                c["rows_skipped_before_inspection"]+=n
                reasons.add("work_budget");continue
            group=[]
            for row in rows:
                charge("rows_inspected")
                e=_edge(world,row,subject,predicate,self._context,self._scope_version,role)
                if group and group[-1].id>=e.id:
                    raise ValueError("noncanonical or duplicate observation identity")
                group.append(e)
            new_nodes={e.object for e in group if e.object not in self._distances}
            if (c["accepted_nodes"]+len(new_nodes)>budget.max_nodes or
                    len(self._distances)+len(new_nodes)>self._total.max_nodes):
                reasons.add("node_budget");continue
            # Transactional distance relaxation. New edges leave subject only;
            # a new shorter route to an existing node can change downstream
            # distances along already verified local edges. Never commit a
            # partial relaxation if the work budget ends.
            pending={}
            queue=deque()
            failed=False
            def relax(obj,d):
                prior=pending.get(obj,self._distances.get(obj))
                if prior is None or d<prior:
                    pending[obj]=d;queue.append((obj,d))
            for e in group:
                if not charge("reachability_steps"):
                    failed=True;break
                relax(e.object,self._distances[subject]+1)
            while queue and not failed:
                node,d=queue.popleft()
                if not charge("reachability_steps"):
                    failed=True;break
                if pending[node]!=d:
                    continue
                for target in self._adjacency.get(node,()):
                    if not charge("reachability_steps"):
                        failed=True;break
                    relax(target,d+1)
            if failed:
                continue
            # Charge actual query-local index insertions before committing.
            commit_work=len(group)+1+len(pending)
            projected_final=None
            if reserve_final:
                if not charge("reservation_checks"):
                    continue
                projected_final=self._incomplete_final_bound(
                    len(self._edges)+len(group),len(self._slots)+int(old is None),
                    self._closed_slots+1,len(self._distances)+len(new_nodes))
                if m.used+commit_work+projected_final>combined_cap:
                    reasons.add("final_reserve_budget");continue
                m.cap=combined_cap-projected_final
            if not m.can(commit_work):
                reasons.add("work_budget");continue
            charge("index_edges",len(group));charge("index_slots")
            charge("distance_entries",len(pending))
            status=_slot_status(group,role.functional)
            self._slots[key]=SlotEvidence(subject,predicate,role.functional,status,
                                          tuple(e.id for e in group))
            self._edges.extend(group)
            self._closed_slots+=1
            self._adjacency.setdefault(subject,[]).extend(e.object for e in group)
            self._distances.update(pending)
            newly_reached.update(new_nodes)
            c["accepted_edges"]+=len(group);c["accepted_nodes"]+=len(new_nodes)
            depth=max(depth,self._distances[subject]+1)
            changed=True
        if changed:
            count={k:getattr(self._view.cost,k)+c[k] for k in ek}
            count["accepted_edges"]=len(self._edges)
            count["accepted_nodes"]=len(self._distances)
            codes=set(self._view.reason.split("+"))-{"complete"}
            codes.update(reasons|{"leased_extension"})
            self._view=GraphView(self._owner,self._generation,self._context,self._scope_version,
                                 tuple(self._edges),tuple(self._slots.values()),False,
                                 "+".join(sorted(codes)),self._view.seeds,self._view.roles,depth,
                                 ExtractionCost(**count),self._view.domain_dispatch)
            self._digest=self._view.view_digest
        # Recheck the owner pin after computation; trusted immutable Map
        # identity is necessary, a hash match alone is not sufficient.
        if (world is not self._world or world.version!=self._generation or
                world.scope_versions.get(self._context,"")!=self._scope_version):
            self._closed=True
            return finish("refused","stale_owner_snapshot")
        return finish("partial" if reasons else "extended" if changed else "unchanged",
                      "+".join(sorted(reasons)) if reasons else "same_current_owner")

    def finalize(self, world, budget: ExtractionBudget, *,owner: str,token: QueryToken,
                 expected_view: GraphView):
        """Mandatory independent live check and distance parity; retire lease."""
        if not isinstance(budget,ExtractionBudget):
            raise ValueError("explicit final verification budget required")
        c={k:0 for k in vars(LeaseCost())};m=_Meter(budget,c)
        v=Verification(False,"not_run")
        def finish(ok,reason):
            return LeaseFinal(ok,reason,v,LeaseCost(**c))
        fail=self._identity(world,owner,token,expected_view,m)
        if fail:
            return finish(False,fail)
        v=verify_current_view(world,self._view,
                              replace(budget,max_work_units=budget.max_work_units-m.used),
                              owner=owner)
        m.cap=budget.max_work_units-v.work_units
        self._closed=True
        if not v.ok:
            return finish(False,"final_view_"+v.reason)
        if not m.charge("distance_entries",len(v.reached)+len(self._distances)):
            return finish(False,"final_distance_work_budget")
        if dict(v.reached)!=self._distances:
            return finish(False,"incremental_reachability_mismatch")
        return finish(True,"independently_verified_final")
