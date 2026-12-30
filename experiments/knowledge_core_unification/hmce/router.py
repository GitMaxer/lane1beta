"""Experimental bridges between live evidence, contextual forecasts and navigation."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..microfield import is_current, read_memory
from .geometry import unit
from .interventions import MAX_ERROR, MIN_FACTS, Change, _Coverage, _validate
from .law_evolution import ContextLaw, Variant, _candidates, _enough
from .operators import Prediction
from .schema import INDEX, LABELS, _ref
from .zones import ZoneBank, Zones


@dataclass(frozen=True)
class LiveRoute:
    frame: object
    navigation: object

    @property
    def execution_permitted(self):
        return False


def live_read(
    bank, query, cue64, bridge, scope, cues, role, *, categories=(), parameters=()
):
    """No answer attributes enter navigation. Read live facts even with no candidates."""
    nav = bank.read(query, cue64)
    keys = tuple(r[0] for r in nav.ranking[:8]) if nav.winner is not None else ()
    frame = read_memory(
        bridge,
        scope,
        cues,
        role,
        categories=categories,
        parameters=parameters,
        shortlist=keys,
    )
    return LiveRoute(frame, nav)


def current_field(bridge, route, scope, cues, role, *, categories=(), parameters=()):
    if type(route) is not LiveRoute or not is_current(
        bridge,
        route.frame,
        scope,
        cues,
        role,
        categories=categories,
        parameters=parameters,
    ):
        return None
    return Zones.from_field(route.frame.category_geometry())


def hkb_query(
    query, cue64, *, scope, context, time, provenance, uncertain, orientations
):
    """hkb.query.v1 egress. Signed cue is salience only in this protocol."""
    if (
        type(query) is not Zones
        or type(uncertain) is not bool
        or type(time) is not int
        or not 0 <= time < 2**53
        or type(orientations) is not tuple
        or not 1 <= len(orientations) <= 2
    ):
        raise ValueError("bounded HKB query required")
    x = np.asarray(cue64)
    if (
        x.shape != (64,)
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or np.any(x < -1)
        or np.any(x > 1)
    ):
        raise ValueError("bounded cue required")

    def name(v):
        _ref(v)
        if len(v.encode()) > 256 or v.strip() != v or "\x00" in v:
            raise ValueError("invalid wire name")
        return v

    paths = []
    for predicate, source, identity, target, confidence in orientations:
        if (
            source == target
            or type(confidence) not in (int, float)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("directed role pair and confidence required")
        paths.append(
            {
                "predicate": name(predicate),
                "from_role": name(source),
                "identity": name(identity),
                "to_role": name(target),
                "confidence": confidence,
            }
        )
    field = query.microfield()
    micro = {k: field.weights(k) for k in LABELS if field.known[INDEX[k]]}
    packet = {
        "version": "hkb.query.v1",
        "scope": name(scope),
        "context": name(context),
        "time": time,
        "provenance": name(provenance),
        "uncertain": uncertain,
        "cue64": x.astype(float).tolist(),
        "orientations": paths,
        "micro": micro,
    }
    return json.dumps(
        packet, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


@dataclass(frozen=True, eq=False)
class SemanticRevision:
    """One typed exception to an existing law. No inference from the query outcome."""

    status: str
    prior: ContextLaw
    router: ZoneBank | None = None
    variant: Variant | None = None
    checks: tuple = ()

    @property
    def execution_permitted(self):
        return False

    def predict(self, x, query, change=None):
        if not self.prior.current:
            return Prediction("stale")
        if self.status != "split":
            return Prediction(self.status)
        if change is not None and type(change) is not Change:
            raise ValueError("Change required")
        slot = _select(self.router, query)
        if slot is None:
            return Prediction("ambiguous_context")
        branch = self.variant if slot else self.prior.variants[0]
        return branch._predict(unit(x), change, int(slot))

    def rollback(self):
        return self.prior


def _select(bank, query):
    # Residual coordinates are not HMCE category identifiers. Equal salience
    # keeps that frame distinct from the 64 typed coordinates of HKB.
    result = bank.read(query, np.zeros(64))
    if result.winner is None or len(result.ranking) != 2:
        return None
    a, b = result.ranking
    if abs(a[1] - b[1]) > 1e-10 or b[2] - a[2] < 0.005:
        return None
    return result.winner == "exception"


def specialize(prior, facts, probes, fields, *, mode="adaptive"):
    """Generate labels from historical residuals only. Independent review sees no labels."""
    if type(prior) is not ContextLaw or len(prior.variants) != 1:
        raise ValueError("one verified prior required")
    if not prior.current:
        return SemanticRevision("stale", prior)
    if type(facts) is not tuple or type(probes) is not tuple:
        raise ValueError("trial tuples required")
    fit = prior._facts + facts
    review = prior._probes + probes
    _validate(prior._lab, (), review, discovery=fit)
    if (
        type(fields) is not dict
        or set(fields) != {t.group for t in fit + review}
        or any(type(v) is not Zones for v in fields.values())
    ):
        raise ValueError("one input-only observation per group required")
    base = prior.variants[0].recipe
    changed = tuple(t for t in facts if base.error(t) > MAX_ERROR)
    if len(changed) < MIN_FACTS:
        return SemanticRevision("insufficient_conflicts", prior)
    bad = {t.group for t in changed}
    bank = ZoneBank(
        tuple(
            ("exception" if t.group in bad else "base", t.group, fields[t.group])
            for t in fit
        ),
        mode,
    )
    for t in fit + prior._probes:
        if _select(bank, fields[t.group]) is not (t.group in bad):
            return SemanticRevision("inseparable", prior)
    alternate = []
    for t in probes:
        slot = _select(bank, fields[t.group])
        if slot is None:
            return SemanticRevision("ambiguous_context", prior)
        if slot:
            alternate.append(t)
        elif base.error(t) > MAX_ERROR:
            return SemanticRevision("context_mismatch", prior)
    if not _enough(base, alternate):
        return SemanticRevision("insufficient_review", prior)
    found, checks = _candidates(prior._lab, base, changed, alternate)
    if len(found) != 1:
        return SemanticRevision(
            "ambiguous" if found else "refuted", prior, checks=checks
        )
    recipe = found[0]
    coverage = _Coverage.from_probes(recipe, recipe.order, changed, alternate)
    return SemanticRevision("split", prior, bank, Variant(recipe, coverage), checks)
