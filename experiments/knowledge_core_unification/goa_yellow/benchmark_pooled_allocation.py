"""GY02 pooled extraction/verification/proof allocation sensitivity.

Actual HKB Map and pooled GOA implementation, no new index or path-plan
algorithm. All policies start with the same charged FAST direct probe. They
then use identical full query work caps and prospective cumulative allocation
boundaries. FIT/CAL/GATE/HELD owners are disjoint; held topology families are
new. Grid oracle is hindsight diagnostic over tested single-stage allocations,
never a deployed policy. No native physical or wall-clock claims.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import Counter
from hashlib import sha256
from pathlib import Path
from math import log2
from random import Random
import json
import os
import sys

try:
    from . import extraction, proofs, pipeline, pipeline_pooled
    from .benchmark_pipeline import load_actual, PIN
    from .adaptive_routing import Mode, PolicyTrial, admit_against_baselines, _ridge, _dot, _clamp
except ImportError:
    from pooled_snapshot import extraction, proofs, pipeline, pipeline_pooled
    from pooled_snapshot.benchmark_pipeline import load_actual, PIN
    from pooled_snapshot.adaptive_routing import Mode, PolicyTrial, admit_against_baselines, _ridge, _dot, _clamp


FIT = (71003, 71011, 71023, 71039)
CAL = (72007, 72019, 72031, 72043)
GATE = (72101, 72113, 72119, 72139)
HELD = (73009, 73013, 73019, 73037)
FIT_FAMILIES = ("direct", "chain", "parallel", "guarded", "missing", "conflict", "law_fanout", "scope_noise")
NOVEL = ("direct_corroboration", "reconvergent", "guard_false", "large_branch", "functional_path_conflict",
         "late_missing", "multi_law_overlap", "source_replica", "head_mismatch")
CAPS = (96, 192, 384, 768, 1536)
FAST_CAP = 90
MIN_STAGE = 9


@dataclass(frozen=True)
class Allocation:
    name: str
    extraction_permille: int
    verify_cumulative_permille: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or any(type(v) is not int for v in (self.extraction_permille, self.verify_cumulative_permille)):
            raise ValueError("invalid allocation")
        if not 0 <= self.extraction_permille <= self.verify_cumulative_permille <= 1000:
            raise ValueError("nonmonotone allocation boundaries")

    def boundaries(self, cap):
        if type(cap) is not int or cap < 0:
            raise ValueError("nonnegative integer cap required")
        if self.name == "thirds":
            return cap // 3, 2 * (cap // 3)
        return cap * self.extraction_permille // 1000, cap * self.verify_cumulative_permille // 1000


GRID = (
    Allocation("thirds", 333, 666),
    Allocation("e20v60", 200, 600),
    Allocation("e30v85", 300, 850),
    Allocation("e35v90", 350, 900),
    Allocation("e40v80", 400, 800),
    Allocation("e45v90", 450, 900),
    Allocation("e50v85", 500, 850),
    Allocation("e50v100", 500, 1000),
    Allocation("e60v90", 600, 900),
    Allocation("e66v100", 666, 1000),
    Allocation("e80v100", 800, 1000),
    Allocation("waterfall", 1000, 1000),
)
BY_NAME = {a.name: a for a in GRID}
STATIC = ("thirds_depth", "thirds_deep", "e35v90_depth", "e35v90_deep", "e50v85_depth",
          "e50v100_depth", "e66v100_depth", "waterfall_depth", "waterfall_deep",
          "shape_depth", "shape_deep")
LEARNED = ("mean_depth", "mean_deep", "robust_depth", "robust_deep")


@dataclass(frozen=True)
class AllocationReceipt:
    allocation: str
    cap: int
    extraction_boundary: int
    verification_cumulative_boundary: int
    extraction_work: int
    verification_work: int
    proof_work: int
    complete_view: bool
    verification_ok: bool

    @property
    def total(self):
        return self.extraction_work + self.verification_work + self.proof_work


def shape(query, rules, mode):
    roles = {query.predicate}
    max_depth = 1
    if mode != Mode.FAST:
        for rule in rules:
            if rule.conclusion == query.predicate:
                roles.update(rule.chain)
                if rule.guard:
                    roles.add(rule.guard[0])
                max_depth = max(max_depth, len(rule.chain))
    ordered = tuple(sorted(roles))
    depth = 1 if mode in (Mode.FAST, Mode.LOCAL) else min(max_depth, 2) if mode == Mode.STRUCTURAL else max_depth
    return ordered, depth


def allocated_stage(world, owner, scope, query, rules, mode, cap, allocation, audit_rules=False):
    """Same pooled operators, only prospective phase boundaries differ."""
    e_cap, v_boundary = allocation.boundaries(cap)
    roles, depth = shape(query, rules, mode)
    eb = pipeline_pooled._pooled(e_cap)
    if len(roles) > eb.max_roles or not eb.max_lookups:
        receipt = AllocationReceipt(allocation.name, cap, e_cap, v_boundary, 0, 0, 0, False, False)
        return pipeline.Stage(mode, cap, 0, extraction.ExtractionCost(),
                              extraction.Verification(False, "budget"), None, "insufficient_role_budget"), None, receipt
    request = extraction.GraphRequest(owner, world.version, scope, roles, depth, subjects=(query.subject,),
                                      expected_scope_version=world.scope_versions.get(scope, ""))
    view = extraction.extract_view(world, request, eb, owner=owner)
    ew = view.cost.work_units
    if ew > e_cap:
        raise AssertionError("extraction exceeds prospective boundary")
    v_cap = v_boundary - ew
    v = extraction.verify_current_view(world, view, pipeline_pooled._pooled(v_cap), owner=owner)
    vw = v.work_units
    if vw > v_cap or ew + vw > v_boundary:
        raise AssertionError("verification exceeds cumulative boundary")
    if not v.ok:
        return (pipeline.Stage(mode, cap, ew + vw, view.cost, v, None, "view_refused:" + v.reason), view,
                AllocationReceipt(allocation.name, cap, e_cap, v_boundary, ew, vw, 0, view.complete, False))
    result = proofs.reason(view, query, () if mode == Mode.FAST else rules,
                           current_owner=owner, current_generation=world.version,
                           current_scope_version=world.scope_versions.get(scope, ""),
                           current_law_versions=world.scope_versions, budget=cap-ew-vw,
                           force_rules=bool(audit_rules and mode != Mode.FAST))
    pw = result.work
    receipt = AllocationReceipt(allocation.name, cap, e_cap, v_boundary, ew, vw, pw, view.complete, True)
    if receipt.total > cap:
        raise AssertionError("total exceeds prospective stage cap")
    return pipeline.Stage(mode, cap, receipt.total, view.cost, v, result), view, receipt


@dataclass(frozen=True)
class Case:
    group: str
    task: int
    family: str
    owner: str
    world: object
    query: object
    rules: tuple
    expected: tuple[str, tuple[str, ...]]
    budget: int


def make_case(h, seed, task, family):
    rng = Random(seed * 4_000_037 + task)
    owner = f"pooled-owner-{seed}-{task}"
    entities = {x: "node" for x in ("entry", "goal", "wrong", "side", "yes", "no", "a", "b", "c", "alt", "u", "v")}
    branch = family in {"parallel", "reconvergent", "large_branch", "functional_path_conflict"}
    head_multi = family in {"parallel", "large_branch", "law_fanout", "multi_law_overlap"}
    roles = tuple(h.Role(name, "node", "node", not ((name == "head" and head_multi) or (name == "r1" and branch)))
                  for name in ("head", "r1", "r2", "r3", "r4", "q1", "q2", "q3", "q4", "g", "noise"))
    depth = rng.randint(2, 4)
    if family in {"direct", "direct_corroboration"}:
        depth = 1
    path = tuple(f"r{i+1}" for i in range(depth))
    spine = ("entry", "a", "b", "c")[:depth] + ("goal",)
    facts = []
    def add(a, role, b, *, scope="C", source=None):
        entities.setdefault(a, "node")
        entities.setdefault(b, "node")
        facts.append(h.Fact(f"e{len(facts):04d}", scope, a, role, b, source or f"s{len(facts)}"))
    add("side", "noise", "side")
    if family in {"direct", "direct_corroboration"}:
        for j in range(1 if family == "direct" else rng.randint(3, 8)):
            add("entry", "head", "goal", source=f"support{j}")
    else:
        for i, (a, role, b) in enumerate(zip(spine, path, spine[1:])):
            if family in {"missing", "late_missing"} and i == depth - 1:
                if family == "late_missing":
                    add(a, role, b, scope="OTHER")
                continue
            add(a, role, b)
            if family == "source_replica":
                for j in range(2 + task % 3):
                    add(a, role, b, source=f"corroborating_{i}_{j}")
            if family == "conflict" and i == depth - 1:
                add(a, role, "wrong", source="conflict")
        if branch:
            width = (rng.randint(2, 4) if family == "parallel" else rng.randint(6, 10) if family == "large_branch" else rng.randint(3, 6))
            for j in range(width):
                node = f"branch_{j}_1"
                add("entry", "r1", node)
                for i in range(1, depth):
                    destination = ("goal" if family == "reconvergent" else f"endpoint{j}") if i == depth - 1 else f"branch_{j}_{i+1}"
                    add(node, path[i], destination)
                    node = destination
        if family in {"guarded", "guard_false"}:
            add("entry", "g", "no" if family == "guard_false" else "yes")
        if family in {"law_fanout", "multi_law_overlap"}:
            add("entry", "q1", "alt")
            add("alt", "q2", "wrong" if task % 2 else "goal")
            if family == "multi_law_overlap":
                # Shared first step + separate suffix; typed roles preserved.
                add("a", "q3", "u")
                add("u", "q4", "v")
        if family == "head_mismatch":
            add("entry", "head", "wrong", source="head_source")
    if family in {"scope_noise", "direct_corroboration", "source_replica"}:
        for j in range(64 + task % 3 * 32):
            add(f"other{j}", "noise", "side", scope="OTHER")
    world = h.Map(entities, roles, tuple(facts))
    query = proofs.Query("entry", "head")
    if family in {"direct", "direct_corroboration"}:
        expected = ("fact", tuple(sorted({f.obj for f in world.lookup("C", "entry", "head")})))
        rules = ()
    else:
        law = h.Law("law", path, "head", guard=("g", "yes") if family in {"guarded", "guard_false"} else None)
        laws = [law]
        if family in {"law_fanout", "multi_law_overlap"}:
            laws.append(h.Law("other", ("q1", "q2"), "head"))
        if family == "multi_law_overlap":
            laws.append(h.Law("shared", ("r1", "q3", "q4"), "head"))
        answer = h.read(world, laws, "C", "entry", budget=8192)
        expected = ("derived", tuple(answer.values)) if answer.status in {"supported", "inferred", "dependent_match"} else (
            ("unknown", ()) if answer.status == "unknown" else ("refused", ()))
        rules = tuple(proofs.Rule.from_hkb(world, l, "entry") for l in laws)
    return Case(f"pooled-seed-{seed}", task, family, owner, world, query, rules,
                expected, CAPS[(seed + task) % len(CAPS)])


def cohort(h, seeds, families, repeats=2):
    return tuple(make_case(h, seed, task, family) for seed in seeds for task, family in enumerate(families * repeats))


def semantic(case, stage):
    if stage is None or stage.result is None:
        return "unresolved", (), False
    r = stage.result
    if stage.mode == Mode.FAST and case.rules and r.status != "refused":
        return "provisional_direct", (), False
    if r.status in {"fact", "derived"} and r.complete:
        return r.status, tuple(sorted(w.object for w in r.witnesses)), True
    if r.status == "unknown" and r.complete:
        return "unknown", (), True
    if r.status == "refused":
        return "refused", (), True
    return r.status, (), False


def quality(case, stage):
    typ, vals, final = semantic(case, stage)
    return float(final and (typ, vals) == case.expected)


def common_probe(case):
    cap = min(case.budget, FAST_CAP)
    stage, view = pipeline_pooled.pooled_stage(case.world, case.owner, "C", case.query, case.rules, Mode.FAST, cap,
                                               audit_rules=bool(case.rules))
    if not 0 <= stage.measured <= cap:
        raise AssertionError("common FAST exceeded cap")
    return stage


def execute(case, mode, remaining, allocation):
    before = case.world.version
    stage, view, receipt = allocated_stage(case.world, case.owner, "C", case.query, case.rules, mode, remaining,
                                            allocation, audit_rules=bool(case.rules))
    if receipt.total != stage.measured or case.world.version != before:
        raise AssertionError("stage meter/snapshot mismatch")
    if stage.result and stage.result.execution_permitted:
        raise AssertionError("unapproved execution")
    if view and (view.owner != case.owner or view.generation != before):
        raise AssertionError("stale/wrong owner")
    return stage, receipt


def features(case, mode, remaining, direct, previous):
    """Only rule shape and already measured stage diagnostics (no HKB lookup)."""
    roles, depth = shape(case.query, case.rules, mode)
    result = previous.result
    return (1., min(1., remaining/1536), log2(max(1, remaining))/log2(1536), len(roles)/16,
            depth/4, len(case.rules)/8, sum(r.guard is not None for r in case.rules)/8,
            min(1., direct.extraction.rows_inspected/32), min(1., direct.extraction.accepted_edges/32),
            min(1., previous.extraction.accepted_edges/64), min(1., previous.extraction.accepted_nodes/64),
            previous.measured/case.budget, float(previous.verification.ok),
            min(1., len(result.unresolved)/32) if result else 1.,
            *(float(previous.mode == m) for m in Mode))


@dataclass(frozen=True)
class FitRow:
    group: str
    mode: Mode
    allocation: str
    x: tuple[float, ...]
    correct: float
    work_fraction: float


@dataclass(frozen=True)
class Model:
    mode: Mode
    allocation: str
    quality_weights: tuple[float, ...]
    cost_weights: tuple[float, ...]
    over: float
    under: float
    fit_rows: int
    cal_rows: int


def q75(v):
    x = sorted(v)
    return x[(3 * len(x) + 3)//4 - 1]


def fit_allocators(fit, cal):
    if {r.group for r in fit} & {r.group for r in cal}:
        raise ValueError("FIT/residual CAL overlap")
    models = {}
    for mode in (Mode.LOCAL, Mode.STRUCTURAL, Mode.DEEP):
        for a in GRID:
            tr = [r for r in fit if (r.mode, r.allocation) == (mode, a.name)]
            cr = [r for r in cal if (r.mode, r.allocation) == (mode, a.name)]
            if min(len(tr),len(cr)) < 12 or min(len({r.group for r in tr}),len({r.group for r in cr})) < 3:
                continue
            q = _ridge([(r.x,r.correct) for r in tr],1.)
            w = _ridge([(r.x,r.work_fraction) for r in tr],1.)
            grouped = {}
            for r in cr:
                prediction = _clamp(_dot(q,r.x),0,1)-.1*_clamp(_dot(w,r.x),0,1)
                actual = r.correct-.1*r.work_fraction
                grouped.setdefault(r.group,[]).append(prediction-actual)
            over = max(q75(max(0.,v) for v in vals) for vals in grouped.values())
            under = max(q75(max(0.,-v) for v in vals) for vals in grouped.values())
            models[(mode,a.name)] = Model(mode,a.name,q,w,over,under,len(tr),len(cr))
    return models


def select_allocation(policy, case, mode, remaining, direct, previous, models):
    p = policy.rsplit("_",1)[0]
    if p in BY_NAME:
        return BY_NAME[p], "fixed"
    if p == "shape":
        roles, depth = shape(case.query,case.rules,mode)
        # Predeclared deterministic allocation based on role/depth complexity
        # and a measured direct slot; no unseen data access.
        if len(roles)*depth >= 12 or direct.extraction.rows_inspected >= 4:
            return BY_NAME["e50v100"], "typed_shape"
        return BY_NAME["e35v90"], "typed_shape"
    x = features(case,mode,remaining,direct,previous)
    scores = []
    for a in GRID:
        m = models.get((mode,a.name))
        if m is None:
            continue
        q = _clamp(_dot(m.quality_weights,x),0,1)
        w = _clamp(_dot(m.cost_weights,x),0,1)
        utility = q-.1*w
        scores.append((utility,a,m))
    if not scores:
        return BY_NAME["waterfall"], "unsupported_static_fallback"
    scores.sort(key=lambda t:(-t[0],t[1].name))
    if p == "mean":
        return scores[0][1], "expected_verified_utility"
    if p == "robust":
        fallback = next((t for t in scores if t[1].name == "waterfall"),None)
        if fallback is None:
            return BY_NAME["waterfall"], "unsupported_static_fallback"
        upper = fallback[0]+fallback[2].under
        winner = max(scores,key=lambda t:(t[0]-t[2].over,t[1].name))
        if winner[1].name != "waterfall" and winner[0]-winner[2].over >= upper+.005:
            return winner[1], "empirical_interval_dominance"
        return BY_NAME["waterfall"], "overlap_static_fallback"
    raise ValueError(policy)


def mode_menu(case, plan):
    if not case.rules:
        return ()
    if plan == "deep":
        return (Mode.DEEP,)
    depth=max(len(r.chain) for r in case.rules)
    start=Mode.LOCAL if depth==1 else Mode.STRUCTURAL if depth==2 else Mode.DEEP
    return tuple(m for m in (Mode.LOCAL,Mode.STRUCTURAL,Mode.DEEP) if m>=start)


def all_feedback(cases):
    rows=[]
    actual_work=actual_stage_calls=0
    for case in cases:
        direct=common_probe(case)
        actual_work += direct.measured
        actual_stage_calls += 1
        if not case.rules or semantic(case,direct)[2]:
            continue
        remaining=case.budget-direct.measured
        if remaining<MIN_STAGE:
            continue
        # Observe all allocations for each independently feasible mode from
        # the same initial read. Also collect subsequent states induced by
        # predeclared static partial-stage paths, rather than inventing labels.
        def sample(prev, rem, mode):
            nonlocal actual_work, actual_stage_calls
            x=features(case,mode,rem,direct,prev)
            done={}
            for a in GRID:
                stage,r=execute(case,mode,rem,a)
                actual_work+=r.total
                actual_stage_calls+=1
                rows.append(FitRow(case.group,mode,a.name,x,quality(case,stage),r.total/case.budget))
                done[a.name]=(stage,r)
            return done
        first={}
        for mode in (Mode.LOCAL,Mode.STRUCTURAL,Mode.DEEP):
            first[mode]=sample(direct,remaining,mode)
        # First-stage results above are actually executed once and reused only
        # as immutable FIT prefix receipts, not counted as new executions.
        keys=set()
        for mode in (Mode.LOCAL,Mode.STRUCTURAL):
            for name in ("thirds","waterfall","e35v90"):
                prev,rc=first[mode][name]
                rem=remaining-rc.total
                if rem<MIN_STAGE or semantic(case,prev)[2]:
                    continue
                for nxt in (m for m in (Mode.STRUCTURAL,Mode.DEEP) if m>mode):
                    key=(nxt,features(case,nxt,rem,direct,prev))
                    if key in keys:
                        continue
                    keys.add(key)
                    sample(prev,rem,nxt)
    return tuple(rows),{"actual_stage_calls":actual_stage_calls,"actual_work":actual_work,"feedback_rows":len(rows)}


def evaluate(case,policy,models):
    direct=common_probe(case)
    charged=direct.measured
    previous=direct
    receipts=[]
    mode_sequence=["FAST"]
    if case.rules and not semantic(case,previous)[2]:
        for mode in mode_menu(case,policy.rsplit("_",1)[1]):
            remaining=case.budget-charged
            if remaining<MIN_STAGE:
                break
            allocation,why=select_allocation(policy,case,mode,remaining,direct,previous,models)
            previous,r=execute(case,mode,remaining,allocation)
            charged+=r.total
            receipts.append((r,why,previous.refusal,semantic(case,previous)[0]))
            mode_sequence.append(mode.name)
            if semantic(case,previous)[2]:
                break
    status,vals,final=semantic(case,previous)
    q=quality(case,previous)
    return {"group":case.group,"task":str(case.task),"family":case.family,"cap":case.budget,"work":charged,
            "quality":q,"unsafe":bool(final and status in {"fact","derived","unknown"} and not q),
            "status":status,"expected":case.expected[0],"modes":mode_sequence,
            "direct_work":direct.measured,"receipts":receipts,"direct_only":not case.rules}


def oracle_ceiling(cases):
    successes=attempts=work=unsafe=0
    success_min_work=0
    by_family=Counter()
    for c in cases:
        direct=common_probe(c)
        attempts+=1
        work+=direct.measured
        if quality(c,direct):
            successes+=1
            by_family[c.family]+=1
            success_min_work+=direct.measured
            continue
        if not c.rules or semantic(c,direct)[2] or c.budget-direct.measured<MIN_STAGE:
            continue
        best=None
        rem=c.budget-direct.measured
        for mode in (Mode.LOCAL,Mode.STRUCTURAL,Mode.DEEP):
            for a in GRID:
                stage,r=execute(c,mode,rem,a)
                attempts+=1
                work+=r.total
                q=quality(c,stage)
                status,_,final=semantic(c,stage)
                unsafe+=int(final and status in {"fact","derived","unknown"} and not q)
                if q:
                    total=direct.measured+r.total
                    best=total if best is None else min(best,total)
        if best is not None:
            successes+=1
            by_family[c.family]+=1
            success_min_work+=best
    return {"queries":len(cases),"correct_ceiling_grid_single_stage":successes,"min_work_on_successful_queries":success_min_work,
            "actual_oracle_stage_calls":attempts,"actual_oracle_work":work,"unsafe_attempts":unsafe,
            "correct_by_family":dict(by_family),"note":"hindsight over tested mode/allocation menu, not deployable or theorem"}


def trials(rows):
    return [PolicyTrial(r["group"],r["task"],r["cap"],r["work"],r["quality"],r["unsafe"]) for r in rows]


def summary(rows):
    receipts=[item for r in rows for item in r["receipts"]]
    return {"queries":len(rows),"correct":int(sum(r["quality"] for r in rows)),"unsafe":sum(r["unsafe"] for r in rows),
            "work":sum(r["work"] for r in rows),"direct_work":sum(r["direct_work"] for r in rows),
            "cap_violations":sum(r["work"]>r["cap"] for r in rows),
            "mean_net_utility":sum(r["quality"]-.1*r["work"]/r["cap"] for r in rows)/len(rows),
            "extraction_work":sum(r.extraction_work for r,_,_,_ in receipts),
            "verification_work":sum(r.verification_work for r,_,_,_ in receipts),
            "proof_work":sum(r.proof_work for r,_,_,_ in receipts),
            "allocation_boundary_violations":sum(not(r.extraction_work<=r.extraction_boundary and
                 r.extraction_work+r.verification_work<=r.verification_cumulative_boundary and r.total<=r.cap) for r,_,_,_ in receipts),
            "mode_counts":dict(Counter(m for r in rows for m in r["modes"])),
            "allocation_counts":dict(Counter(r.allocation for r,_,_,_ in receipts)),
            "allocation_reason_counts":dict(Counter(why for _,why,_,_ in receipts)),
            "stage_refusals":dict(Counter(reason for _,_,reason,_ in receipts if reason)),
            "statuses":dict(Counter(r["status"] for r in rows)),
            "direct_nonfast":sum(r["direct_only"] and len(r["modes"])>1 for r in rows)}


def pins():
    m=(pipeline_pooled,pipeline,extraction,proofs)
    out={x.__name__.rsplit(".",1)[-1]:sha256(Path(x.__file__).read_bytes()).hexdigest() for x in (*m,sys.modules[PolicyTrial.__module__])}
    out["benchmark_pooled_allocation"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return out


def run(h):
    before=pins()
    fit_fs,cal_fs,gate_fs=cohort(h,FIT,FIT_FAMILIES),cohort(h,CAL,FIT_FAMILIES),cohort(h,GATE,FIT_FAMILIES)
    # Verify exact one-third parity before entering the qualification.
    parity=0
    for case in fit_fs:
        for mode in Mode:
            cap=case.budget
            expected,v=pipeline_pooled.pooled_stage(case.world,case.owner,"C",case.query,case.rules,mode,cap,audit_rules=bool(case.rules))
            got,view,_=allocated_stage(case.world,case.owner,"C",case.query,case.rules,mode,cap,BY_NAME["thirds"],audit_rules=bool(case.rules))
            if got!=expected or view!=v:
                raise AssertionError("one-third pooled parity failure")
            parity+=1
    fit,fit_work=all_feedback(fit_fs)
    cal,cal_work=all_feedback(cal_fs)
    models=fit_allocators(fit,cal)
    gate_runs={p:[evaluate(c,p,models) for c in gate_fs] for p in (*STATIC,*LEARNED)}
    admission={p:admit_against_baselines(trials(gate_runs[p]),{b:trials(gate_runs[b]) for b in STATIC},
                          cost_penalty=.1,min_net_gain=.005,group_noninferiority=True) for p in LEARNED}
    admitted=[p for p,a in admission.items() if a.admitted]
    chosen=max(admitted,key=lambda p:(admission[p].candidate_utility,p)) if admitted else admission[LEARNED[0]].fallback
    # Gate complete before novel owners constructed/evaluated.
    held=cohort(h,HELD,NOVEL)
    held_runs={p:[evaluate(c,p,models) for c in held] for p in (*STATIC,*LEARNED)}
    if pins()!=before:
        raise RuntimeError("actual pooled source changed during experiment")
    return {"hkb_sha256":PIN,"pooled_source_sha256":before,
            "protocol":{"FIT":FIT,"residual_CAL":CAL,"GATE":GATE,"HELD":HELD,"fit_families":FIT_FAMILIES,
                        "held_families":NOVEL,"caps":CAPS,"fast_cap":FAST_CAP,"min_stage":MIN_STAGE,
                        "fit_queries":len(fit_fs),"cal_queries":len(cal_fs),"gate_queries":len(gate_fs),"held_queries":len(held),
                        "grid":[asdict(a) for a in GRID],"min_net_gain":.005,"group_noninferiority":True},
            "thirds_exact_parity":parity,"FIT":fit_work,"residual_CAL":cal_work,"models":len(models),
            "gate":{p:asdict(a) for p,a in admission.items()},"selected_policy":chosen,
            "gate_controls":{p:summary(r) for p,r in gate_runs.items()},"held_diagnostic":{p:summary(r) for p,r in held_runs.items()},
            "held_by_family":{p:{f:summary([r for r in rows if r["family"]==f]) for f in NOVEL}for p,rows in held_runs.items()},
            "held_by_cap":{p:{str(cap):summary([r for r in rows if r["cap"]==cap]) for cap in CAPS}for p,rows in held_runs.items()},
            "fit_oracle":oracle_ceiling(fit_fs),"cal_oracle":oracle_ceiling(cal_fs),"gate_oracle":oracle_ceiling(gate_fs),
            "held_oracle_diagnostic":oracle_ceiling(held)}


if __name__=="__main__":
    print(json.dumps(run(load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
