"""Precharged immutable finite compatibility graph construction.

Structural builder only. Complete ordered receipt coverage is not semantic
authentication: caller must separately qualify current HKB/source/version.
Explicit pairs or direct masks have no closed-classification authority by
themselves. Never bypass CompatibilityGraph's original validating constructor.
All charges are a deterministic logical scalar/graph-width-word schedule,
not CPU instruction count, HKB read cost, wall time, or physiology.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    from .operators import CompatibilityGraph, MAX_VERTICES
except ImportError:
    from operators import CompatibilityGraph, MAX_VERTICES

RELATIONS=("same_proposition","coobserved_typed_join","coobserved_subject",
           "functional_conflict","unknown")
POSITIVE=RELATIONS[:3]


@dataclass(frozen=True)
class BuildReceipt:
    status: str
    reason: str
    graph: CompatibilityGraph|None
    work: int
    budget: int
    constructor_work: int
    compatible_pairs: int
    forbidden_pairs: int
    unknown_pairs: int
    # Ordered pair shape closure only; not HKB source/generation authority.
    receipt_coverage_checked: bool=False

    @property
    def ok(self):
        return self.status=="built" and self.graph is not None


@dataclass(frozen=True)
class MaskAssemblyReceipt:
    status: str
    reason: str
    rows: tuple[int,...]|None
    forbidden: tuple[int,...]|None
    work: int
    budget: int
    compatible_pairs: int
    forbidden_pairs: int
    unknown_pairs: int
    receipt_coverage_checked: bool=False

    @property
    def ok(self):
        return self.status=="assembled" and self.rows is not None and self.forbidden is not None


class _Budget(Exception):pass
class _Refuse(Exception):pass


class _Build:
    def __init__(self,ids,budget):
        if type(budget) is not int or budget<0:
            raise ValueError("nonnegative builder budget required")
        self.ids=ids;self.budget=budget;self.work=0
        self.n=len(ids) if type(ids) is tuple else 0
        self.words=max(1,(min(self.n,MAX_VERTICES)+63)//64)
        self.lookup=None;self.constructor_work=0
        self.positive=0;self.negative=0;self.covered=False

    def pay(self,s=0,b=0):
        cost=s+self.words*b
        if self.work+cost>self.budget:raise _Budget
        self.work+=cost

    def need(self,condition,reason):
        if not condition:raise _Refuse(reason)

    def verify_ids(self):
        self.pay(3)
        self.need(type(self.ids) is tuple and self.n<=MAX_VERTICES,"bounded_id_tuple")
        lookup={}
        for i,key in enumerate(self.ids):
            self.pay(4)
            self.need(type(key) is str and bool(key) and key not in lookup,"duplicate_or_invalid_id")
            lookup[key]=i
        self.lookup=lookup

    def allocate(self):
        self.pay(2+2*self.n)
        return [0]*self.n,[0]*self.n

    def add_edge(self,rows,forbid,i,j,hard):
        # Precharged row bit tests (self/duplicate/overlap), two shifts
        # and symmetric update; all graph-width word operations.
        self.pay(3,8)
        self.need(i!=j,"self_pair")
        bi,bj=1<<i,1<<j
        self.need(not((rows[i]|forbid[i])&bj),"duplicate_or_overlap_pair")
        target=forbid if hard else rows
        target[i]|=bj;target[j]|=bi
        if hard:self.negative+=1
        else:self.positive+=1

    def freeze(self,rows,forbid):
        self.pay(2+2*self.n)
        return tuple(rows),tuple(forbid)

    def receipts(self,receipts,receipt_type):
        self.verify_ids()
        self.pay(3)
        self.need(type(receipts) is tuple and len(receipts)==self.n*(self.n-1)//2,
                  "incomplete_or_excess_pair_coverage")
        rows,forbid=self.allocate()
        pos=0
        for i in range(self.n):
            for j in range(i+1,self.n):
                self.pay(12)
                r=receipts[pos];pos+=1
                if type(r) is tuple:
                    self.need(len(r)==3,"pair_receipt_shape")
                    left,right,relation=r
                elif receipt_type is not None and type(r) is receipt_type:
                    # Caller supplies the concrete qualified FactGraph
                    # PairReceipt type. No arbitrary duck-typed objects.
                    try:left,right,relation=r.left,r.right,r.relation
                    except AttributeError as exc:raise _Refuse("pair_receipt_fields") from exc
                else:
                    raise _Refuse("pair_receipt_type")
                self.need(type(left) is str and type(right) is str and
                          left==self.ids[i] and right==self.ids[j],"foreign_duplicate_or_reordered_pair")
                self.need(type(relation) is str and relation in RELATIONS,"unknown_classification_label")
                if relation!="unknown":
                    self.add_edge(rows,forbid,i,j,relation=="functional_conflict")
        self.covered=True
        return self.freeze(rows,forbid)

    def explicit(self,compatible_pairs,forbidden_pairs):
        self.verify_ids();self.pay(4)
        limit=self.n*(self.n-1)//2
        self.need(type(compatible_pairs) is tuple and type(forbidden_pairs) is tuple and
                  len(compatible_pairs)+len(forbidden_pairs)<=limit,"bounded_edge_inventory")
        rows,forbid=self.allocate()
        for pairs,hard in ((compatible_pairs,False),(forbidden_pairs,True)):
            for pair in pairs:
                self.pay(8)
                self.need(type(pair) is tuple and len(pair)==2,"edge_pair_shape")
                left,right=pair
                self.need(type(left) is str and type(right) is str and
                          left in self.lookup and right in self.lookup,"foreign_edge_id")
                self.add_edge(rows,forbid,self.lookup[left],self.lookup[right],hard)
        return self.freeze(rows,forbid)

    def direct(self,rows,forbidden):
        self.verify_ids();self.pay(4)
        self.need(type(rows) is tuple and type(forbidden) is tuple and
                  len(rows)==len(forbidden)==self.n,"immutable_mask_shape")
        positive=0;negative=0
        for i,(r,f) in enumerate(zip(rows,forbidden)):
            # Reject arbitrary oversized ints before any graph-width bit
            # operation or popcount. No unbounded input conversion.
            self.pay(6)
            self.need(type(r) is int and type(f) is int and r>=0 and f>=0 and
                      r.bit_length()<=self.n and f.bit_length()<=self.n,
                      "invalid_or_oversized_mask")
            self.pay(2,6)
            self.need(not (r&f) and not ((r|f)&(1<<i)),"overlap_or_self_mask")
            positive+=r.bit_count();negative+=f.bit_count()
        self.pay(2)
        # Odd directed count is already impossible under symmetry. Even
        # counts still require original constructor's full symmetry check.
        self.need(positive%2==0 and negative%2==0,"asymmetric_directed_count")
        self.positive=positive//2;self.negative=negative//2
        return rows,forbidden

    def construct(self,rows,forbid):
        # Precharge original CompatibilityGraph.__post_init__ entire bounded
        # schedule. For a valid graph, directed counts are exact; invalid
        # asymmetric masks receive the same upper charge before rejection.
        scalar,bitops=constructor_schedule(self.n,2*(self.positive+self.negative))
        before=self.work
        self.pay(scalar,bitops)
        self.constructor_work=self.work-before
        try:return CompatibilityGraph(self.ids,rows,forbid)
        except ValueError as exc:raise _Refuse("constructor_validation:"+str(exc)) from exc

    def unknown(self):
        return max(0,self.n*(self.n-1)//2-self.positive-self.negative)


def constructor_schedule(n,directed_entries):
    """Logical bound for original validating constructor's known loops.

    Fixed shape checks, unique ID loop/set, all adjacency-row validation,
    and one visited directed positive/forbidden adjacency per symmetry
    check. Constructor scans every directed entry on valid masks, so
    precharge uses actual directed counts, not all possible pairs.
    """
    if type(n) is not int or not 0<=n<=MAX_VERTICES:
        raise ValueError("vertex count")
    if type(directed_entries) is not int or not 0<=directed_entries<=n*(n-1):
        raise ValueError("directed entry count")
    # Per-ID+row 11 scalar/9 bitset operations; each directed-entry
    # lowbit iteration and reverse adjacency check 2 scalar/6 bitset.
    return 10+11*n+2*directed_entries,1+9*n+6*directed_entries


def _build(ids,budget,fn):
    meter=_Build(ids,budget);graph=None
    try:
        rows,forbid=fn(meter)
        graph=meter.construct(rows,forbid)
        status="built";reason="structural_graph"
    except _Budget:
        status="budget_exhausted";reason="build_budget"
    except _Refuse as exc:
        status="refused";reason=str(exc)
    return BuildReceipt(status,reason,graph,meter.work,budget,meter.constructor_work,
                        meter.positive,meter.negative,meter.unknown(),meter.covered and status=="built")


def build_from_pair_receipts(ids,receipts,*,budget:int,receipt_type=None)->BuildReceipt:
    """Complete canonical pair sequence including unknown; no truth auth."""
    return _build(ids,budget,lambda b:b.receipts(receipts,receipt_type))


def build_from_explicit_pairs(ids,compatible_pairs,forbidden_pairs,*,budget:int)->BuildReceipt:
    """Structural edges only; caller separately qualifies classification."""
    return _build(ids,budget,lambda b:b.explicit(compatible_pairs,forbidden_pairs))


def build_from_masks(ids,rows,forbidden,*,budget:int)->BuildReceipt:
    """Structural direct masks; no HKB closure/authentication by itself."""
    return _build(ids,budget,lambda b:b.direct(rows,forbidden))


def assemble_masks_from_pair_receipts(ids,receipts,*,budget:int,receipt_type=None)->MaskAssemblyReceipt:
    """Explicit metered mask assembly if direct masks do not yet exist."""
    meter=_Build(ids,budget);rows=forbid=None
    try:
        rows,forbid=meter.receipts(receipts,receipt_type)
        status="assembled";reason="complete_pair_shape"
    except _Budget:
        status="budget_exhausted";reason="assembly_budget"
    except _Refuse as exc:
        status="refused";reason=str(exc)
    return MaskAssemblyReceipt(status,reason,rows,forbid,meter.work,budget,
                 meter.positive,meter.negative,meter.unknown(),meter.covered and status=="assembled")
