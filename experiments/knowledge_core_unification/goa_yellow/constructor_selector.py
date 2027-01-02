"""Exact charged constructor choice after shared finite-mask ingestion.

Both original edge-scan and opt-in transpose classes fully validate.
Choose the cheaper *declared validation charge*, not a density heuristic.
The selector pays both schedule calculations once. Original constructor
schedule excludes formula preflight; transpose fixed schedule includes 12
scalar preflight, so its validation-only charge subtracts that component.
No fallback if selected validator rejects, no graph on insufficient work.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    from .operators import CompatibilityGraph
    from .graph_builder import _Build,_Budget,_Refuse,BuildReceipt,constructor_schedule
    from .transpose_graph import TransposeCompatibilityGraph,transpose_constructor_schedule
except ImportError:
    from operators import CompatibilityGraph
    from graph_builder import _Build,_Budget,_Refuse,BuildReceipt,constructor_schedule
    from transpose_graph import TransposeCompatibilityGraph,transpose_constructor_schedule

SELECTOR_FEE=28


def constructor_choices(n:int,directed_entries:int)->tuple[int,int]:
    """Shape-only validation charges (both formulas included elsewhere).

    Return original validating charge O and transpose validation charge
    V=T−schedule_scalar. This is not a graph/provenance check.
    """
    s,b=constructor_schedule(n,directed_entries)
    words=max(1,(n+63)//64)
    old=s+b*words
    t=transpose_constructor_schedule(n)
    return old,t.total-t.schedule_scalar


@dataclass(frozen=True)
class SelectedBuildReceipt:
    build: BuildReceipt
    selector_work: int
    original_validation_charge: int|None
    transpose_validation_charge: int|None
    selected_constructor: str|None

    @property
    def ok(self):return self.build.ok

    @property
    def graph(self):return self.build.graph

    @property
    def work(self):return self.build.work

    @property
    def budget(self):return self.build.budget

    @property
    def status(self):return self.build.status

    @property
    def reason(self):return self.build.reason

    @property
    def constructor_work(self):return self.build.constructor_work

    @property
    def receipt_coverage_checked(self):return self.build.receipt_coverage_checked

    @property
    def offline_validation_min(self):
        if self.original_validation_charge is None or self.transpose_validation_charge is None:return None
        return min(self.original_validation_charge,self.transpose_validation_charge)


def _select_build(ids,budget,input_fn):
    b=_Build(ids,budget)
    selector_work=0;old_charge=new_charge=selected=None;graph=None
    try:
        rows,forbid=input_fn(b)
        # Prepaid route work: original formula, closed-form padded transpose
        # schedule, n-word weighting and comparison/choice. Includes the
        # 12 scalar transpose schedule calculation once.
        b.pay(SELECTOR_FEE)
        selector_work=SELECTOR_FEE
        old_charge,new_charge=constructor_choices(b.n,2*(b.positive+b.negative))
        if old_charge<=new_charge:
            selected="original";charge=old_charge;ctor=CompatibilityGraph
        else:
            selected="transpose";charge=new_charge;ctor=TransposeCompatibilityGraph
        before=b.work
        b.pay(charge)
        b.constructor_work=b.work-before
        try:graph=ctor(b.ids,rows,forbid)
        except ValueError as exc:
            # Never fall back to another constructor on graph invalidity.
            raise _Refuse(f"{selected}_validation:{exc}") from exc
        status="built";reason=f"selected_{selected}_structural_graph"
    except _Budget:
        status="budget_exhausted";reason="build_or_selector_budget"
    except _Refuse as exc:
        status="refused";reason=str(exc)
    build=BuildReceipt(status,reason,graph,b.work,budget,b.constructor_work,
                       b.positive,b.negative,b.unknown(),b.covered and status=="built")
    return SelectedBuildReceipt(build,selector_work,old_charge,new_charge,selected)


def build_selected_from_pair_receipts(ids,receipts,*,budget:int,receipt_type=None)->SelectedBuildReceipt:
    """Complete canonical pair sequence checked; no source authentication."""
    return _select_build(ids,budget,lambda b:b.receipts(receipts,receipt_type))


def build_selected_from_explicit_pairs(ids,compatible_pairs,forbidden_pairs,*,budget:int)->SelectedBuildReceipt:
    """Same explicit classified edge ingestion, then validating selector."""
    return _select_build(ids,budget,lambda b:b.explicit(compatible_pairs,forbidden_pairs))


def build_selected_from_masks(ids,rows,forbidden,*,budget:int)->SelectedBuildReceipt:
    """Same already-materialized immutable mask input, no hidden assembly."""
    return _select_build(ids,budget,lambda b:b.direct(rows,forbidden))
