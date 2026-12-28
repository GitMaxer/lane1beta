"""V593 matched, stock native Mesh recovery x ALIF release experiment.

Only a disposable independently restored evaluator with an externally pinned
logical runtime may be used. The four predeclared arms use the existing native
generation runner; no score or token injection, no mechanics changed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe


@dataclass(frozen=True,slots=True)
class RecoveryArm:
    name:str
    extra_windows:int
    release:bool


ARMS=(RecoveryArm("control",0,False),RecoveryArm("release_only",0,True),
      RecoveryArm("recovery_only",1,False),RecoveryArm("combined",1,True))


def _eventful(row):
    raw=row.get("raw_decisions")
    if type(raw) is not list or not raw or any(type(r.get("eventful")) is not bool for r in raw):
        raise ValueError("factorial actual native decision receipt required")
    return any(r["eventful"] for r in raw)


def _rows(report):
    if (type(report) is not dict or report.get("observed_rollout_receipts_verified") is not True
            or type(report.get("rows")) is not list or not report["rows"]):
        raise ValueError("factorial verified native report required")
    rows={}
    for row in report["rows"]:
        key=row.get("case_id")
        if (type(key) is not str or not key or key in rows
                or type(row.get("physical_ticks")) is not int or row["physical_ticks"]<=0
                or any(type(row.get(k)) is not bool for k in ("empty","immediate_eos","content_exact","completed_correct","learned_eos"))):
            raise ValueError("factorial invalid native case row")
        _eventful(row);rows[key]=row
    return rows


def compare_arm(control, experimental):
    """Paired case comparison; event availability is not answer accuracy."""
    a=_rows(control);b=_rows(experimental)
    if set(a)!=set(b) or any(a[k]["family_id"]!=b[k]["family_id"] for k in a):
        raise ValueError("factorial matched case inventory required")
    def delta(fn):
        gained=sum(not fn(a[k]) and fn(b[k]) for k in a)
        lost=sum(fn(a[k]) and not fn(b[k]) for k in a)
        return {"control":sum(fn(x) for x in a.values()),"candidate":sum(fn(x) for x in b.values()),"gained":gained,"lost":lost}
    events=delta(_eventful);eos=delta(lambda x:x["immediate_eos"]);content=delta(lambda x:x["content_exact"]);correct=delta(lambda x:x["completed_correct"])
    ticks_a=sum(x["physical_ticks"] for x in a.values());ticks_b=sum(x["physical_ticks"] for x in b.values())
    veto=[]
    if events["gained"]<=events["lost"]:veto.append("no_net_event_availability_gain")
    if eos["gained"]>eos["lost"]:veto.append("immediate_eos_regression")
    if correct["lost"]:veto.append("lost_completed_correct_case")
    if correct["gained"]<=0:veto.append("no_new_completed_correct_case")
    if ticks_b>2*ticks_a:veto.append("physical_tick_ratio_over_two")
    return dict(paired_cases=len(a),eventful_cases=events,immediate_eos=eos,
                content_exact=content,completed_correct=correct,
                control_ticks=ticks_a,candidate_ticks=ticks_b,
                physical_tick_ratio=ticks_b/ticks_a,
                diagnostic_candidate_pass=not veto,veto_reasons=veto,release_permitted=False)


def run_factorial(evaluator,cases,*,expected_runtime_sha256,order_offset=0,disposable=False,
                  max_tokens=4,max_physical_ticks=2000,max_seconds=180.):
    """Same full initial and after-run runtime digest for every declared arm."""
    cases=tuple(cases)
    if (disposable is not True or type(evaluator) is not ZiwagoPureSynapticDialogueOrganismV14
            or type(expected_runtime_sha256) is not str or len(expected_runtime_sha256)!=64
            or any(c not in "0123456789abcdef" for c in expected_runtime_sha256)
            or type(order_offset) is not int or not 0<=order_offset<len(ARMS)
            or not cases or len(cases)>64 or any(type(c) is not GenerationCase for c in cases)
            or type(max_tokens) is not int or not 1<=max_tokens<=16
            or type(max_physical_ticks) is not int or not 1<=max_physical_ticks<=20000
            or type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or not 0<max_seconds<=600):
        raise ValueError("factorial scope/budget")
    def pin():return data_sha256(evaluator.export_runtime_state(reuse_tensors=True,versions={}))
    if pin()!=expected_runtime_sha256:
        raise ValueError("factorial initial runtime pin mismatch")
    order=ARMS[order_offset:]+ARMS[:order_offset];reports={}
    for arm in order:
        if pin()!=expected_runtime_sha256:raise ValueError("factorial pre-arm runtime drift")
        try:
            r=run_native_generation_probe(evaluator,cases,max_tokens=max_tokens,max_physical_ticks=max_physical_ticks,
                   max_seconds=max_seconds,mesh_recovery_extra_windows=arm.extra_windows,release_adaptation=arm.release)
        except (RuntimeError,ValueError,TimeoutError) as exc:
            if pin()!=expected_runtime_sha256:raise ValueError("factorial blocked arm changed owner") from exc
            r=dict(status="blocked_native_arm",error=str(exc),release_permitted=False)
        if pin()!=expected_runtime_sha256:raise ValueError("factorial exact runtime rollback failure")
        reports[arm.name]=dict(arm={"extra_windows":arm.extra_windows,"release":arm.release},
                               runtime_before_sha256=expected_runtime_sha256,
                               runtime_after_sha256=expected_runtime_sha256,report=r)
    control=reports["control"]["report"];comparisons={}
    if control.get("observed_rollout_receipts_verified") is True:
        for arm in ARMS[1:]:
            r=reports[arm.name]["report"]
            if r.get("observed_rollout_receipts_verified") is True:
                comparisons[arm.name]=compare_arm(control,r)
    return dict(order=tuple(a.name for a in order),arms=reports,comparisons=comparisons,
                exact_restore_verified=True,release_permitted=False)
