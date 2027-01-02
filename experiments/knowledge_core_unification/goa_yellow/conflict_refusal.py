"""Minimal conditional refusal witness for an actual encountered conflict.

This is not a positive inference or HKB global-status replacement. An
observed functional slot with multiple distinct objects is insufficient by
itself for a body-law refusal: establish an active authorized guard and a
directed observed prefix from the query subject to that exact slot. Missing,
truncated, stale and unrelated conflicts never qualify. Full current local-
view verification against the immutable owner remains mandatory.
"""
from collections import defaultdict
from dataclasses import asdict,dataclass,replace
from hashlib import sha256
import json

from .extraction import EdgeRef,ExtractionBudget,GraphView,Verification,verify_current_view,_name
from .path_extraction import PathPlan,PathSpec
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current


@dataclass(frozen=True)
class ConflictHop:
    subject: str
    predicate: str
    object: str
    receipts: tuple[EdgeRef,...]


@dataclass(frozen=True)
class ConflictWitness:
    owner: str
    generation: str
    context: str
    scope_version: str
    view_digest: str
    plan_digest: str
    kind: str  # head | guard | body
    law_id: str | None
    conflict_slot: tuple[str,str]
    conflict_receipts: tuple[EdgeRef,...]
    prefix: tuple[ConflictHop,...]=()
    guard_receipts: tuple[EdgeRef,...]=()
    # Local witness only; final live current verification still required.
    execution_permitted: bool=False

    @property
    def digest(self):
        return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,
                                 separators=(",",":"),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ConflictSearch:
    witness: ConflictWitness|None
    reason: str
    work: int
    # This producer establishes a local structural witness, not owner authority.
    execution_permitted: bool=False


@dataclass(frozen=True)
class ConflictRefusal:
    """Only after independently verified actual current admitted slots."""
    witness: ConflictWitness
    status: str="refused"
    reason: str="conflicting_derivation"
    complete: bool=False  # deliberately not a full/global HKB proof
    certificate_kind: str="local_conditional_conflict"
    witnesses: tuple=()
    execution_permitted: bool=False


@dataclass(frozen=True)
class ConflictAdmission:
    refusal: ConflictRefusal|None
    reason: str
    local_work: int
    current_view: Verification
    type_work: int=0

    @property
    def work_units(self):
        return self.local_work+self.current_view.work_units+self.type_work


class _Limit(Exception):pass
class _Meter:
    def __init__(self,cap):
        self.cap=cap;self.work=0
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Limit
        self.work+=n


class _Local:
    """Bounded current-view index; no owner lookup or source inference."""
    def __init__(self,v,m):
        self.v=v;self.m=m;self.slots={};self.edges={};self.cache={}
        if (type(v.edges) is not tuple or type(v.slots) is not tuple or
                len(v.edges)>4096 or len(v.slots)>4096):
            raise ValueError("view_shape")
        for e in v.edges:
            m.charge()
            if (not isinstance(e,EdgeRef) or not _name(e.id) or e.id in self.edges or
                    (e.context,e.version,e.scope_version)!=(v.context,v.generation,v.scope_version) or
                    type(e.polarity) is not int or e.polarity!=1 or e.status!="observation" or
                    type(e.functional) is not bool):
                raise ValueError("invalid_edge")
            self.edges[e.id]=e
        for s in v.slots:
            m.charge()
            key=(s.subject,s.predicate)
            if (key in self.slots or type(s.functional) is not bool or
                    s.status not in ("observed","missing","conflict","truncated") or
                    type(s.edge_ids) is not tuple or len(s.edge_ids)>len(v.edges)):
                raise ValueError("invalid_slot")
            self.slots[key]=s

    def rows(self,key):
        self.m.charge()
        if key in self.cache:return self.cache[key]
        s=self.slots.get(key)
        if s is None:return None,()
        self.m.charge(len(s.edge_ids))
        rows=[]
        for eid in s.edge_ids:
            e=self.edges.get(eid)
            if e is None or (e.subject,e.predicate)!=key or e.functional!=s.functional:
                raise ValueError("invalid_slot_receipt")
            rows.append(e)
        if len(set(s.edge_ids))!=len(s.edge_ids):
            raise ValueError("duplicate_slot_receipt")
        values={e.object for e in rows}
        if s.status in ("missing","truncated") and rows:
            raise ValueError("partial_slot")
        if s.status=="observed" and (not values or (s.functional and len(values)>1)):
            raise ValueError("false_observed")
        if s.status=="conflict" and (not s.functional or len(values)<2):
            raise ValueError("false_conflict")
        ans=s,tuple(rows);self.cache[key]=ans
        return ans


def _identity(view,plan,expected):
    return (isinstance(view,GraphView) and isinstance(plan,PathPlan) and
            expected==plan.digest and
            (view.owner,view.generation,view.context)==(plan.owner,plan.generation,plan.context) and
            (plan.expected_scope_version is None or
             view.scope_version==plan.expected_scope_version))


def find_conflict_witness(view:GraphView,plan:PathPlan,conflict_slot:tuple[str,str],
                          budget:int,*,expected_plan_digest:str) -> ConflictSearch:
    """Independent local backward reachability for one encountered conflict.

    Does not trust an engine-provided path, source count or proof status.
    Build reverse hops only over the bounded admitted observed slots and
    relevant prefix predicates. Authoritative current Map validation is a
    separate required operation before a refusal can be admitted.
    """
    if type(budget) is not int or budget<0:
        raise ValueError("nonnegative conflict budget required")
    m=_Meter(budget)
    def finish(witness,why):return ConflictSearch(witness,why,m.work)
    try:
        # Shape checks before hashing any untrusted large view.
        if (not isinstance(view,GraphView) or not isinstance(plan,PathPlan) or
                type(view.edges) is not tuple or type(view.slots) is not tuple or
                len(view.edges)>4096 or len(view.slots)>4096 or
                type(conflict_slot) is not tuple or len(conflict_slot)!=2 or
                not all(map(_name,conflict_slot))):
            return finish(None,"invalid_shape")
        m.charge(1+len(plan.paths))
        if not _identity(view,plan,expected_plan_digest):
            return finish(None,"unauthorized_or_stale_plan")
        local=_Local(view,m)
        slot,conflict=local.rows(conflict_slot)
        if slot is None or slot.status!="conflict":
            return finish(None,"no_closed_functional_conflict")

        def found(kind,law_id,prefix=(),guard=()):
            return finish(ConflictWitness(view.owner,view.generation,view.context,
                                          view.scope_version,view.view_digest,plan.digest,
                                          kind,law_id,conflict_slot,conflict,prefix,guard),
                          "local_conflict_witness")

        if conflict_slot==(plan.subject,plan.head):
            return found("head",None)
        # Exact conflicting guard is an encountered functional clash even if
        # the guard cannot activate a body; it is not an observed inactive
        # guard or open-world missing guard.
        for path in plan.paths:
            m.charge()
            if path.guard is not None and conflict_slot==(plan.subject,path.guard[0]):
                return found("guard",path.id)
        # Candidate law prefixes, bucketed by explicit length; shortest first
        # without an unmetered search/sort over unknown topology.
        buckets={}
        relevant=set()
        guard_cache={}
        for path in plan.paths:
            m.charge(1+len(path.chain))
            occurrences=[i for i,pred in enumerate(path.chain) if pred==conflict_slot[1]]
            if not occurrences:continue
            guard=()
            if path.guard:
                if path.guard not in guard_cache:
                    gs,gr=local.rows((plan.subject,path.guard[0]))
                    m.charge(len(gr))
                    guard_cache[path.guard]=(gs is not None and gs.status=="observed" and
                                             gs.functional and all(e.object==path.guard[1] for e in gr),gr)
                active,guard=guard_cache[path.guard]
                if not active:continue
            for i in occurrences:
                prefix=path.chain[:i]
                buckets.setdefault(i,[]).append((path,prefix,guard))
                relevant.update(prefix)
        if not buckets:return finish(None,"conflict_not_on_active_declared_path")
        # A first-hop conflict can be verified without a reverse graph.
        for path,prefix,guard in buckets.get(0,()):
            m.charge()
            if conflict_slot[0]==plan.subject:
                return found("body",path.id,(),guard)
        reverse={}
        for key,s in local.slots.items():
            m.charge()
            if s.status!="observed" or s.predicate not in relevant:
                continue
            _,rows=local.rows(key)
            groups={}
            for e in rows:
                m.charge()
                groups.setdefault(e.object,[]).append(e)
            for obj,refs in groups.items():
                m.charge()
                reverse.setdefault((s.predicate,obj),[]).append(
                    ConflictHop(s.subject,s.predicate,obj,tuple(refs)))
        # Walk only backwards from the actual conflicting subject. Prefix
        # reachability needs one witness; no independence or support claim.
        for depth in sorted(buckets):
            if depth==0:continue
            for path,prefix,guard in buckets[depth]:
                m.charge()
                frontier={conflict_slot[0]:()}
                for pred in reversed(prefix):
                    nxt={}
                    for obj,suffix in frontier.items():
                        m.charge()
                        for hop in reverse.get((pred,obj),()):
                            m.charge()
                            if hop.subject not in nxt:
                                nxt[hop.subject]=(hop,)+suffix
                    frontier=nxt
                    if not frontier:break
                if plan.subject in frontier:
                    return found("body",path.id,frontier[plan.subject],guard)
        return finish(None,"conflict_unreachable_by_closed_active_prefix")
    except _Limit:
        return finish(None,"conflict_work_budget")
    except (ValueError,TypeError,AttributeError,KeyError):
        return finish(None,"invalid_local_conflict_view")


def verify_conflict_witness(view,plan,witness,budget,*,expected_plan_digest):
    """Independent explicit witness check over the same bounded local view.

    For consumer/tamper tests; full current owner validation remains external
    to this local check. Returns (ok, reason, measured local work).
    """
    if type(budget) is not int or budget<0:
        raise ValueError("nonnegative witness verification budget required")
    m=_Meter(budget)
    def out(ok,why):return ok,why,m.work
    try:
        m.charge()
        if (not isinstance(witness,ConflictWitness) or not isinstance(view,GraphView) or
                type(view.edges) is not tuple or type(view.slots) is not tuple or
                len(view.edges)>4096 or len(view.slots)>4096 or
                type(witness.prefix) is not tuple or len(witness.prefix)>16 or
                type(witness.conflict_receipts) is not tuple or len(witness.conflict_receipts)>len(view.edges) or
                type(witness.guard_receipts) is not tuple or len(witness.guard_receipts)>len(view.edges) or
                not _identity(view,plan,expected_plan_digest) or
                (witness.owner,witness.generation,witness.context,witness.scope_version)!=
                (view.owner,view.generation,view.context,view.scope_version) or
                witness.view_digest!=view.view_digest or witness.plan_digest!=plan.digest or
                witness.execution_permitted is not False):
            return out(False,"witness_pin_mismatch")
        local=_Local(view,m)
        slot,rows=local.rows(witness.conflict_slot)
        if slot is None or slot.status!="conflict" or rows!=witness.conflict_receipts:
            return out(False,"conflict_receipt_mismatch")
        if witness.kind=="head":
            return out(witness.conflict_slot==(plan.subject,plan.head) and witness.law_id is None
                       and not witness.prefix and not witness.guard_receipts,
                       "head_check")
        path=None
        for p in plan.paths:
            m.charge()
            if p.id==witness.law_id:path=p;break
        if path is None:return out(False,"unknown_law")
        if witness.kind=="guard":
            return out(path.guard is not None and witness.conflict_slot==(plan.subject,path.guard[0])
                       and not witness.prefix and not witness.guard_receipts,"guard_check")
        if witness.kind!="body":return out(False,"unknown_conflict_kind")
        if path.guard:
            s,rows=local.rows((plan.subject,path.guard[0]))
            if (s is None or s.status!="observed" or not s.functional or rows!=witness.guard_receipts
                    or any(e.object!=path.guard[1] for e in rows)):
                return out(False,"inactive_or_wrong_guard")
        elif witness.guard_receipts:return out(False,"unexpected_guard")
        if len(witness.prefix)>=len(path.chain):
            return out(False,"prefix_too_long")
        subject=plan.subject
        for i,hop in enumerate(witness.prefix):
            m.charge()
            if not isinstance(hop,ConflictHop) or (hop.subject,hop.predicate)!=(subject,path.chain[i]):
                return out(False,"invalid_directed_prefix")
            s,rows=local.rows((subject,hop.predicate))
            if s is None or s.status!="observed":return out(False,"unclosed_prefix")
            actual=tuple(e for e in rows if e.object==hop.object)
            if not actual or actual!=hop.receipts:return out(False,"prefix_receipt_mismatch")
            subject=hop.object
        if witness.conflict_slot!=(subject,path.chain[len(witness.prefix)]):
            return out(False,"unreachable_conflict")
        return out(True,"verified_local_prefix")
    except _Limit:return out(False,"conflict_work_budget")
    except (ValueError,TypeError,AttributeError,KeyError):return out(False,"invalid_local_witness")


def admit_current_conflict(binding,world,laws,plan,view,target,budget:ExtractionBudget,
                           *,owner,expected_plan_digest) -> ConflictAdmission:
    """Independent current owner admission, suitable outside demand runner.

    Charge actual HKB law/pin type checks, full admitted-slot verification,
    then independent minimal local search. Output local conditional refusal
    only; not a claim about all HKB laws or independently supported facts.
    """
    if (not isinstance(binding,HKBReadBinding) or binding.source_sha256!=PINNED_CORE_SHA256 or
            not _binding_current(binding) or type(world) is not binding.map_type or
            not isinstance(budget,ExtractionBudget)):
        raise ValueError("actual pinned HKB binding and budget required")
    iv=Verification(False,"not_run")
    m=_Meter(budget.max_work_units)
    def finish(refusal,reason,local=0):
        return ConflictAdmission(refusal,reason,local,iv,m.work)
    try:
        m.charge()
        if (not isinstance(plan,PathPlan) or owner!=plan.owner or world.version!=plan.generation or
                not _identity(view,plan,expected_plan_digest) or
                world.scope_versions.get(plan.context,"")!=view.scope_version):
            return finish(None,"stale_or_unauthorized_plan")
        if type(laws) is not tuple or len(laws)!=len(plan.paths):
            return finish(None,"law_declaration_mismatch")
        for l,p in zip(laws,plan.paths):
            if type(l) is not binding.law_type or l.head!=plan.head or PathSpec.from_hkb(l)!=p:
                return finish(None,"law_declaration_mismatch")
            m.charge(2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions))
            world.check(l,plan.subject)
            if any(world.scope_versions.get(k)!=pin for k,pin in l.fit_versions):
                return finish(None,"stale_law_pin")
    except _Limit:return finish(None,"conflict_type_budget")
    except (ValueError,TypeError,AttributeError,KeyError):return finish(None,"invalid_law")
    iv=verify_current_view(world,view,replace(budget,max_work_units=budget.max_work_units-m.work),
                           owner=owner)
    if not iv.ok:return finish(None,"current_view_"+iv.reason)
    local=find_conflict_witness(view,plan,target,budget.max_work_units-m.work-iv.work_units,
                                expected_plan_digest=expected_plan_digest)
    if local.witness is None:return finish(None,local.reason,local.work)
    w=local.witness
    reason="conflicting_conclusion" if w.kind=="head" else "conflicting_derivation"
    return finish(ConflictRefusal(w,reason=reason),"current_local_refusal",local.work)
