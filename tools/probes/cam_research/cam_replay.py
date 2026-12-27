"""CAM-Dynamics D12: detached replay planning and E/I resource shadows.

Only caller-attested, train-owned observations enter a chronological window.
This module never executes SWR, consumes ATP, updates synapses, or installs a
scheduler. Utility estimates are hypothetical predictions, not evidence that
an episode or transition improves native behavior.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from typing import Iterable, Mapping, Sequence

_MAX_TICK = (1 << 63) - 1


def _identifier(x: object, name: str) -> str:
    if not isinstance(x, str) or not x or x.strip() != x:
        raise ValueError(f"{name} must be a nonempty, exact string identity")
    return x


def _digest(x: object, name: str) -> str:
    if not isinstance(x, str) or len(x) != 64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError(f"{name} must be an exact lowercase SHA-256")
    return x


def _tick(x: object, name: str) -> int:
    if type(x) is not int or not 0 <= x <= _MAX_TICK:
        raise ValueError(f"{name} must be a nonnegative int64 identity")
    return x


def _number(x: object, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        v = float(x)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name} outside finite allowed range")
    return v


def _unit(x: object, name: str) -> float:
    return _number(x, name, lo=0.0, hi=1.0)


def _sum(values: Iterable[float], name: str) -> float:
    try:
        v = math.fsum(values)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"nonfinite {name}") from exc
    if not math.isfinite(v):
        raise ValueError(f"nonfinite {name}")
    return v


@dataclass(frozen=True)
class Chronology:
    """Observed episode stamp, matching native hippocampus provenance fields.

    ``previous_tick`` attests the timestamp, not the content, of the predecessor.
    Missing predecessor rows do not become synthesized replay events.
    """
    source_sha256: str
    trajectory_id: str
    step: int
    tick: int
    previous_tick: int | None

    def __post_init__(self) -> None:
        _digest(self.source_sha256, "source_sha256")
        _identifier(self.trajectory_id, "trajectory_id")
        _tick(self.step, "step")
        _tick(self.tick, "tick")
        if self.step == 0:
            if self.previous_tick is not None:
                raise ValueError("step zero has no predecessor")
        elif self.previous_tick is None or _tick(self.previous_tick, "previous_tick") >= self.tick:
            raise ValueError("nonzero step needs an earlier predecessor tick")

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "Chronology":
        fields = {"source_sha256", "trajectory_id", "step", "tick", "previous_tick"}
        if not isinstance(record, Mapping) or set(record) != fields:
            raise ValueError("invalid native chronology schema")
        return cls(**dict(record))

    @property
    def lineage(self) -> tuple[str, str]:
        return (self.source_sha256, self.trajectory_id)

    @property
    def key(self) -> tuple[str, str, int]:
        return (*self.lineage, self.step)


@dataclass(frozen=True)
class ReplayEpisode:
    """Detached train-owned observation plus externally estimated utility.

    gain is the predicted signed improvement in a train/dev loss, need is a
    [0,1] weight. Missing gain/need is unknown, not zero. Utility may be used
    only when both values and their train/dev provenance are supplied. A rare
    flag is a caller-provided protection marker rather than an inferred label.
    Cost is positive and in declared abstract units, not measured ATP.
    """
    episode_id: str
    family_id: str
    chronology: Chronology | None
    cost: float
    split: str = "train"
    gain: float | None = None
    need: float | None = None
    score_split: str | None = None
    score_source_sha256: str | None = None
    score_family_id: str | None = None
    retention_risk: float = 0.0
    rare: bool = False
    diversity_tag: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.episode_id, "episode_id")
        _identifier(self.family_id, "family_id")
        if self.chronology is not None and not isinstance(self.chronology, Chronology):
            raise ValueError("chronology must be an immutable Chronology or None")
        if self.split != "train":
            raise ValueError("only train-owned episodes may enter replay planning")
        cost = _number(self.cost, "episode cost", lo=0.0)
        if cost <= 0.0:
            raise ValueError("episode cost must be positive")
        _unit(self.retention_risk, "retention_risk")
        if type(self.rare) is not bool:
            raise ValueError("rare flag must be bool")
        if self.diversity_tag is not None:
            _identifier(self.diversity_tag, "diversity_tag")
        if (self.gain is None) != (self.need is None):
            raise ValueError("utility estimate requires both gain and need")
        if self.gain is None:
            if any(x is not None for x in (self.score_split, self.score_source_sha256, self.score_family_id)):
                raise ValueError("score provenance requires an actual estimate")
        else:
            _number(self.gain, "gain")
            _unit(self.need, "need")
            if self.score_split not in ("train", "dev"):
                raise ValueError("utility scores must be train/dev-only")
            _digest(self.score_source_sha256, "score_source_sha256")
            _identifier(self.score_family_id, "score_family_id")
            if self.score_split == "dev" and self.score_family_id == self.family_id:
                raise ValueError("dev and episode train families must be distinct")

    @property
    def tag(self) -> str:
        return self.diversity_tag or self.family_id


@dataclass(frozen=True)
class _Audit:
    rows: dict[str, ReplayEpisode]
    chains: tuple[tuple[str, ...], ...]
    excluded: dict[str, str]
    conflicts: dict[tuple[str, str], tuple[str, ...]]
    edges: tuple[tuple[str, str], ...]


def _analyze(episodes: Iterable[ReplayEpisode], forbidden_families: Iterable[str] = ()) -> _Audit:
    if isinstance(forbidden_families, (str, bytes)):
        raise ValueError("forbidden families must be an iterable of exact IDs, not text")
    forbidden = {_identifier(s, "forbidden family") for s in forbidden_families}
    rows: dict[str, ReplayEpisode] = {}
    slots: dict[tuple[str, str], dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    source_rows: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    excluded: dict[str, str] = {}
    train_families: set[str] = set()
    dev_families: set[str] = set()
    for e in episodes:
        if not isinstance(e, ReplayEpisode):
            raise ValueError("expected ReplayEpisode records")
        if e.episode_id in rows:
            raise ValueError("duplicate episode_id")
        if e.family_id in forbidden or e.score_family_id in forbidden:
            raise ValueError("heldout/forbidden family supplied to replay planner")
        train_families.add(e.family_id)
        if e.score_split == "train":
            train_families.add(e.score_family_id)
        if e.score_split == "dev":
            dev_families.add(e.score_family_id)
        rows[e.episode_id] = e
        c = e.chronology
        if c is None:
            excluded[e.episode_id] = "unknown_chronology"
            continue
        slots[c.lineage][c.step].add(c.tick)
        if c.step:
            slots[c.lineage][c.step - 1].add(c.previous_tick)
        source_rows[c.key].append(e.episode_id)
    if train_families & dev_families:
        raise ValueError("train and dev family IDs overlap")

    # Same necessary consistency check as native _chronology_conflicts:
    # all asserted slots must have a single possible tick and enough integer
    # room for missing steps. Quarantine the entire contradictory lineage.
    conflicts = {}
    for lineage, slot in slots.items():
        reasons = set()
        if any(len(ticks) != 1 for ticks in slot.values()):
            reasons.add("conflicting_step_tick")
        ordered = sorted((s, next(iter(v))) for s, v in slot.items() if len(v) == 1)
        if any(t < s for s, t in ordered):
            reasons.add("insufficient_origin_ticks")
        if any(t2 - t1 < s2 - s1 for (s1, t1), (s2, t2) in zip(ordered, ordered[1:])):
            reasons.add("insufficient_tick_spacing")
        if reasons:
            conflicts[lineage] = tuple(sorted(reasons))
    unique = {}
    for key, ids in source_rows.items():
        if key[:2] in conflicts:
            excluded.update({i: "contradictory_lineage" for i in ids})
        elif len(ids) != 1:
            excluded.update({i: "ambiguous_step_owner" for i in ids})
        else:
            unique[key] = ids[0]

    successors: dict[str, str] = {}
    predecessors: set[str] = set()
    for key, i in sorted(unique.items()):
        j = unique.get((*key[:2], key[2] + 1))
        if j is not None:
            a, b = rows[i].chronology, rows[j].chronology
            if b.previous_tick == a.tick and b.tick > a.tick:
                successors[i] = j
                predecessors.add(j)
    chains = []
    for key, i in sorted(unique.items()):
        if i not in predecessors:
            chain = [i]
            while chain[-1] in successors:
                chain.append(successors[chain[-1]])
            chains.append(tuple(chain))
    assert sum(map(len, chains)) == len(unique)
    return _Audit(rows, tuple(chains), excluded, conflicts, tuple(sorted(successors.items())))


def _audit_result(audit: _Audit) -> dict:
    return {
        "episode_count": len(audit.rows),
        "eligible_episode_count": sum(map(len, audit.chains)),
        "eligible_transition_count": len(audit.edges),
        "attested_chains": [list(c) for c in audit.chains],
        "eligible_forward_transitions": [list(e) for e in audit.edges],
        "exclusions": dict(sorted(audit.excluded.items())),
        "exclusion_counts": dict(sorted(Counter(audit.excluded.values()).items())),
        "chronology_conflicts": [
            {"source_sha256": key[0], "trajectory_id": key[1], "reasons": list(reasons)}
            for key, reasons in sorted(audit.conflicts.items())
        ],
        "claim": "Caller-attested adjacent observations only; no causal or replay utility proof.",
    }


def audit_attested_chains(episodes: Iterable[ReplayEpisode], *, forbidden_families: Iterable[str] = ()) -> dict:
    """Detached chronology audit, independent of utility and storage order."""
    return _audit_result(_analyze(episodes, forbidden_families))


def _random_key(seed: int, ids: tuple[str, ...], purpose: str) -> int:
    # Length-framed UTF-8 bytes prevent identity concatenation collisions.
    d = hashlib.sha256(f"cam-replay-v1:{seed}:{purpose}".encode())
    for i in ids:
        payload = i.encode("utf-8")
        d.update(len(payload).to_bytes(8, "big"))
        d.update(payload)
    return int.from_bytes(d.digest(), "big")


def _cost_for(ids: Sequence[str], costs: Mapping[str, Fraction], edge_cost: Fraction) -> Fraction:
    return sum((costs[i] for i in ids), Fraction(0)) + edge_cost * (len(ids) - 1)


def plan_replay(
    episodes: Iterable[ReplayEpisode], *, budget: float, now_tick: int,
    strategy: str = "utility", max_window: int = 4, direction: str = "forward", seed: int = 0,
    transition_cost: float = 0.0, rare_reserve_fraction: float = 0.2,
    exploration_fraction: float = 0.1, retention_weight: float = 1.0,
    diversity_weight: float = 0.2, recency_weight: float = 0.0,
    recency_scale_ticks: float = 100.0, cost_penalty: float = 0.0,
    forbidden_families: Iterable[str] = (),
) -> dict:
    """Greedy deterministic offline plan, never the active replay scheduler.

    First protect rare observed events up to the reserve target (may overshoot
    by one indivisible rare event if total budget admits it). Next reserve a
    bounded exploration slice; unknown utility is allowed there. Then choose
    nonoverlapping same-chain windows by utility density, recency, or seeded
    uniform episode priority. No claim of global combinatorial optimality.

    ``uniform`` sets a reproducible seed-ranked episode order then admits the
    longest affordable window at that seed; this is a no-utility control, not
    a uniform distribution over differently sized windows. Costs use exact
    binary64 rational arithmetic for budget admission; exposed floats are
    rounded representations of those totals. Distinct plan windows are not
    implicitly connected; each admitted transition belongs to one window.
    Callers comparing recency across sources must attest a common tick scale.
    No cross-source transitions are ever inferred.
    """
    available = Fraction(_number(budget, "budget", lo=0.0))
    if strategy not in ("utility", "recency", "uniform"):
        raise ValueError("strategy must be utility, recency, or uniform")
    if type(max_window) is not int or not 1 <= max_window <= 128:
        raise ValueError("max_window must be an integer in [1,128]")
    if direction not in ("forward", "reverse"):
        raise ValueError("direction must be forward or reverse")
    _tick(seed, "seed")
    t = _tick(now_tick, "now_tick")
    edge_cost = Fraction(_number(transition_cost, "transition_cost", lo=0.0))
    # Fractions denote decimal policy proportions (0.8 + 0.2 is one).
    # Actual cost admission below still uses exact binary64 receipts.
    rare_fraction = Fraction(str(_unit(rare_reserve_fraction, "rare_reserve_fraction")))
    explore_fraction = Fraction(str(_unit(exploration_fraction, "exploration_fraction")))
    if rare_fraction + explore_fraction > 1:
        raise ValueError("combined reserve fractions exceed budget")
    rw, dw, tw, cp = (_number(x, name, lo=0.0) for x, name in (
        (retention_weight, "retention_weight"), (diversity_weight, "diversity_weight"),
        (recency_weight, "recency_weight"), (cost_penalty, "cost_penalty")))
    scale = _number(recency_scale_ticks, "recency_scale_ticks", lo=0.0)
    if scale <= 0.0:
        raise ValueError("recency scale must be positive")
    audit = _analyze(episodes, forbidden_families)
    rows = audit.rows
    for e in rows.values():
        if e.chronology is not None and e.chronology.tick > t:
            raise ValueError("episode chronology cannot be in the future")
    costs = {i: Fraction(float(e.cost)) for i, e in rows.items()}
    selected: set[str] = set()
    selected_tags: Counter[str] = Counter()
    spent = Fraction(0)
    rare_spent = Fraction(0)
    explore_spent = Fraction(0)
    windows: list[dict] = []
    chains = audit.chains if direction == "forward" else tuple(tuple(reversed(c)) for c in audit.chains)
    eligible_ids = {i for chain in chains for i in chain}
    known_utility = {i for i in eligible_ids if rows[i].gain is not None}

    def gain(i: str) -> float | None:
        e = rows[i]
        return None if e.gain is None else float(e.gain) * float(e.need)

    def recency(i: str) -> float:
        age = t - rows[i].chronology.tick
        # ``age/scale`` may overflow for tiny finite scale. In that case the
        # age term is exactly negligible at binary64 resolution.
        ratio = age / scale
        return 1.0 / (1.0 + ratio)

    def score(ids: tuple[str, ...], work: Fraction) -> tuple[float | None, float]:
        estimates = [gain(i) for i in ids]
        if any(v is None for v in estimates):
            return None, _sum((recency(i) for i in ids), "recency") / len(ids)
        novelty = set(rows[i].tag for i in ids)
        diversity = _sum((1.0 / (1.0 + selected_tags[tag]) for tag in sorted(novelty)), "diversity")
        util = _sum([_sum(estimates, "expected gain"),
                     rw * _sum((rows[i].retention_risk for i in ids), "retention risk"),
                     dw * diversity,
                     tw * _sum((recency(i) for i in ids), "recency"),
                     -cp * float(work)], "planned utility")
        return util, _sum((recency(i) for i in ids), "recency") / len(ids)

    def candidates(cap: Fraction, *, known_only: bool = False):
        # Every candidate is a contiguous unselected window of an attested
        # chain. No skip over selected or absent rows; no assumed bridge.
        for chain in chains:
            for start in range(len(chain)):
                work = Fraction(0)
                for end in range(start, min(len(chain), start + max_window)):
                    i = chain[end]
                    if i in selected or (known_only and i not in known_utility):
                        break
                    work += costs[i] + (edge_cost if end > start else 0)
                    if work > cap:
                        break
                    yield chain[start:end + 1], work

    def admit(ids: tuple[str, ...], work: Fraction, phase: str, util: float | None) -> None:
        nonlocal spent, rare_spent, explore_spent
        assert not (set(ids) & selected) and work == _cost_for(ids, costs, edge_cost)
        assert work <= available - spent
        spent += work
        rare_spent += sum((costs[i] for i in ids if rows[i].rare), Fraction(0))
        if phase == "exploration":
            explore_spent += work
        selected.update(ids)
        selected_tags.update(rows[i].tag for i in ids)
        expected = [gain(i) for i in ids]
        windows.append({"phase": phase, "episode_ids": list(ids), "direction": direction,
                        "cost": float(work), "attested_transition_count": len(ids) - 1,
                        "utility": util,
                        "known_expected_gain_sum": _sum((g for g in expected if g is not None), "known gain"),
                        "unknown_utility_count": sum(g is None for g in expected),
                        "rare_episode_count": sum(rows[i].rare for i in ids)})

    # Rare allocation protects actual rare episode cost, not unrelated edge
    # costs or common neighbors. Select individually to maximize protected
    # coverage; these singletons do not claim chronological transitions.
    rare_target = available * rare_fraction
    while rare_spent < rare_target:
        feasible = [i for i in eligible_ids - selected if rows[i].rare and costs[i] <= available - spent]
        if not feasible:
            break
        i = min(feasible, key=lambda x: (costs[x], _random_key(seed, (x,), "rare"), x))
        util, _ = score((i,), costs[i])
        admit((i,), costs[i], "rare_reserve", util)

    explore_target = available * explore_fraction
    while explore_spent < explore_target:
        cap = min(explore_target - explore_spent, available - spent)
        best = None
        for ids, work in candidates(cap):
            rank = (_random_key(seed, (ids[0],), "explore"), -len(ids), ids)
            if best is None or rank < best[0]:
                best = (rank, ids, work)
        if best is None:
            break
        _, ids, work = best
        util, _ = score(ids, work)
        admit(ids, work, "exploration", util)

    while spent < available:
        best = None
        for ids, work in candidates(available - spent, known_only=strategy == "utility"):
            util, recent = score(ids, work)
            if strategy == "utility":
                if util is None or util <= 0.0:
                    continue
                # Fraction avoids density overflow for tiny costs and exact
                # ordering does not depend on floating ratio rounding.
                rank = (-Fraction(util) / work, -len(ids), ids)
            elif strategy == "recency":
                rank = (-recent, -len(ids), ids)
            else:
                rank = (_random_key(seed, (ids[0],), "uniform"), -len(ids), ids)
            if best is None or rank < best[0]:
                best = (rank, ids, work, util)
        if best is None:
            break
        _, ids, work, util = best
        admit(ids, work, "strategy", util)

    selected_edges = [list(pair) for w in windows for pair in zip(w["episode_ids"], w["episode_ids"][1:])]
    valid = set(audit.edges if direction == "forward" else ((b, a) for a, b in audit.edges))
    assert all(tuple(pair) in valid for pair in selected_edges)
    assert spent <= available and len(selected_edges) == sum(w["attested_transition_count"] for w in windows)
    return {**_audit_result(audit),
            "strategy": strategy, "direction": direction, "seed": seed, "now_tick": t,
            "budget": float(available), "spent": float(spent), "remaining": float(available - spent),
            "budget_respected_exactly": spent <= available,
            "exact_budget_receipt": {"budget": str(available), "spent": str(spent),
                                     "remaining": str(available - spent)},
            "transition_cost": float(edge_cost), "rare_target": float(rare_target),
            "rare_event_cost_selected": float(rare_spent),
            "rare_target_reached": rare_spent >= rare_target,
            "exploration_target": float(explore_target), "exploration_cost_selected": float(explore_spent),
            "selected_episode_count": len(selected), "selected_transition_count": len(selected_edges),
            "selected_transitions": selected_edges, "windows": windows,
            "unselected_eligible_episode_ids": sorted(eligible_ids - selected),
            "eligible_unknown_utility_count": len(eligible_ids - known_utility),
            "selected_unknown_utility_count": len(selected - known_utility),
            "known_expected_gain_sum": _sum((w["known_expected_gain_sum"] for w in windows), "plan known gain"),
            "native_scheduler_activated": False,
            "cost_scope": "abstract cost, not measured ATP debit or wall-clock time",
            "utility_scope": "caller estimates with train/dev family provenance; not observed replay benefit"}


def native_chronology_audit(hippocampus, direction: str = "auto", *, event_cost: float = 1.0,
                            transition_cost: float = 1.0) -> dict:
    """Lazy adapter to existing exact native conditional sampler diagnostics.

    The native function calls the read-only _prepare_swr_replay and never
    samples the owner's RNG or writes weights. This is separate from the
    detached utility planner; no estimate is fabricated for native episodes.
    Requires the repository's native PyTorch dependencies at call time.
    """
    from ziwago.memory.address_diagnostics import audit_chronological_replay_candidate
    return audit_chronological_replay_candidate(
        hippocampus, direction, event_cost=_number(event_cost, "event_cost", lo=0.0),
        transition_cost=_number(transition_cost, "transition_cost", lo=0.0))


def compare_replay_strategies(episodes: Iterable[ReplayEpisode], **plan_options) -> dict:
    """Matched abstract-budget control panel, no realized replay evaluation.

    Materialize rows once so all three strategies use the same observations.
    Distinct realized event/transition counts are reported, not silently
    assumed equivalent. A later native trial must additionally match actual
    exposure, physical ticks and receiver state.
    """
    if "strategy" in plan_options:
        raise ValueError("control panel already defines the three strategies")
    rows = tuple(episodes)
    opts = dict(plan_options)
    if "forbidden_families" in opts:
        forbidden = opts["forbidden_families"]
        if isinstance(forbidden, (str, bytes)):
            raise ValueError("forbidden families must be an iterable of exact IDs, not text")
        opts["forbidden_families"] = tuple(forbidden)
    plans = {name: plan_replay(rows, strategy=name, **opts)
             for name in ("utility", "uniform", "recency")}
    return {"plans": plans,
            "matched_abstract_budget": len({p["exact_budget_receipt"]["budget"] for p in plans.values()}) == 1,
            "matched_selected_event_count": len({p["selected_episode_count"] for p in plans.values()}) == 1,
            "matched_selected_transition_count": len({p["selected_transition_count"] for p in plans.values()}) == 1,
            "native_scheduler_activated": False,
            "claim": "planning controls only; no matched native replay outcome"}


def shadow_ei_credit(excitatory_delta: Sequence[float], inhibitory_delta: Sequence[float],
                     excitatory_activity: Sequence[float | None], inhibitory_activity: Sequence[float | None], *,
                     observed: Sequence[bool], protected: Sequence[bool],
                     contact_ids: Sequence[str] | None = None,
                     source_sha256: str | None = None, receipt_tick: int | None = None) -> dict:
    """Signed local E/I proposal, with explicit missing-vs-zero and protection.

    Inhibitory weights are represented as nonnegative magnitudes; a positive
    inhibitory delta reduces predicted net drive. Products use observed
    activity coefficients from a matched interval, not predicted spike output.
    Missing exposures abstain and protected owners receive zero *proposal*.
    No neurophysiological calibration, actual write, or learned inhibition.
    An optional all-or-none identity receipt is caller-attested; without it,
    results are explicitly an anonymous array calculation, not native evidence.
    """
    lengths = [len(v) for v in (excitatory_delta, inhibitory_delta, excitatory_activity,
                               inhibitory_activity, observed, protected)]
    if len(set(lengths)) != 1:
        raise ValueError("E/I arrays and receipt masks must align")
    has_receipt = any(v is not None for v in (contact_ids, source_sha256, receipt_tick))
    if has_receipt:
        if any(v is None for v in (contact_ids, source_sha256, receipt_tick)):
            raise ValueError("E/I identity receipt requires contact IDs, source hash and physical tick")
        _digest(source_sha256, "source_sha256")
        _tick(receipt_tick, "receipt_tick")
        if isinstance(contact_ids, (str, bytes)) or len(contact_ids) != lengths[0]:
            raise ValueError("one exact contact identity is required for every row")
        identities = tuple(_identifier(i, "contact_id") for i in contact_ids)
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate E/I contact identity")
    else:
        identities = (None,) * lengths[0]
    rows, e_sum, i_sum, net = [], [], [], []
    for de, di, ae, ai, obs, prot, identity in zip(excitatory_delta, inhibitory_delta,
                                        excitatory_activity, inhibitory_activity, observed, protected, identities):
        de, di = _number(de, "excitatory_delta"), _number(di, "inhibitory_delta")
        if type(obs) is not bool or type(prot) is not bool:
            raise ValueError("E/I receipt masks require explicit bool values")
        if not obs:
            # Missing activity is legal only for explicitly absent exposure.
            if ae is not None:
                _number(ae, "excitatory_activity", lo=0.0)
            if ai is not None:
                _number(ai, "inhibitory_activity", lo=0.0)
            rows.append({"contact_id": identity, "status": "unobserved", "excitatory_delta": None,
                         "inhibitory_delta": None, "predicted_net_drive_delta": None})
            continue
        ae, ai = _number(ae, "excitatory_activity", lo=0.0), _number(ai, "inhibitory_activity", lo=0.0)
        d_e, d_i = (0.0, 0.0) if prot else (de, di)
        e_effect, i_effect = d_e * ae, d_i * ai
        difference = _sum((e_effect, -i_effect), "E/I drive delta")
        e_sum.append(d_e)
        i_sum.append(d_i)
        net.append(difference)
        rows.append({"contact_id": identity, "status": "protected" if prot else "observed", "excitatory_delta": d_e,
                     "inhibitory_delta": d_i, "predicted_net_drive_delta": difference})
    return {"rows": rows, "observed_count": len(net), "unobserved_count": lengths[0] - len(net),
            "protected_observed_count": sum(r["status"] == "protected" for r in rows),
            "excitatory_signed_delta_sum": _sum(e_sum, "excitatory delta") if net else None,
            "inhibitory_signed_delta_sum": _sum(i_sum, "inhibitory delta") if net else None,
            "predicted_net_drive_delta_sum": _sum(net, "net drive delta") if net else None,
            "source_sha256": source_sha256, "receipt_tick": receipt_tick,
            "receipt_scope": "caller-attested contact identity" if has_receipt else "anonymous detached arrays",
            "weights_written": False, "claim": "linear shadow estimate only, no native dynamic response proof"}


def allocate_shadow_plasticity(delta: Sequence[float], utility: Sequence[float | None], *,
                               energy: float, forecast: float, protected: Sequence[bool],
                               cost: float = 0.1, reserve_fraction: float = 0.5) -> dict:
    """Apply existing predictive-budget reference to detached admissible updates.

    Unknown utility is accounted for and abstains, not treated as observed
    zero. Masks cannot hide invalid nonfinite requests. The allocator charges
    abstract common-cost energy only; it performs no ATP debit or write.
    """
    from ziwago.core.predictive_plasticity_budget import allocate
    if len(delta) != len(utility) or len(delta) != len(protected):
        raise ValueError("plasticity request, utility and protection must align")
    ds, us = [], []
    for d, u, p in zip(delta, utility, protected):
        d = _number(d, "delta", lo=-2.0, hi=2.0)
        u_val = None if u is None else _number(u, "utility", lo=0.0)
        if type(p) is not bool:
            raise ValueError("protection mask requires bool values")
        ds.append(0.0 if p or u is None else d)
        us.append(0.0 if p or u is None else u_val)
    result, charge = allocate(ds, us, energy, forecast, cost, reserve_fraction)
    return {"proposed_deltas": list(result), "predicted_charge": charge,
            "unknown_utility_count": sum(u is None for u in utility),
            "protected_count": sum(protected), "weights_written": False, "energy_debited": False,
            "claim": "detached exact-budget fractional proposal; common abstract cost"}
