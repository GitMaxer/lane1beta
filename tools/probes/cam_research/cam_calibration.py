"""Detached, family-disjoint CAM source reliability calibration.

Only matched per-target source-on/off interventions may be used. The existing
pair builder attests restores, but its legacy rows do not carry the actual
runtime-state fingerprint or mesh-event attestation. Capture must add the
fields documented in fit_source_reliability. A syntactically valid SHA cannot
prove its own provenance; this module validates the explicit capture
contract, while the native capture owner must compute and verify the actual
bytes. No fitting, gate activation, or native state writes occur on import.

The model estimates P(all-source NLL < NLL with this source removed |
pretarget source diagnostics). This is a one-step marginal association, NOT
an optimal joint gain, a free-run claim or a production safety certificate.
The experimental gain is this bounded probability. Unsupported, missing,
unverified, or rejected evidence results in the fixed unit-gain baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Mapping, Sequence

import numpy as np

from ziwago.evaluation.mesh_source_reliability import (
    PAIR_SCHEMA, SOURCE_CONDITIONS, FEATURE_KEYS,
)

MODEL_SCHEMA = "ziwago.cam_source_reliability_calibration.v1"
SOURCES = tuple(SOURCE_CONDITIONS)
_FEATURES = (*FEATURE_KEYS, "cue_norm", "response_position")
_FEATURE_META = {"cue_available", "source_status", "score_semantics"}
_CA3_META = {"trace_status"}
_CA3_FEATURE = "measured_match_resonance"
_SCORE_SEMANTICS = "uncalibrated_context_score_distribution"
_CA3_SCORE_SEMANTICS = "uncalibrated_apical_replay_scores; resonance_scales_mesh_cue"
_MAX_VALUE = 1e12  # diagnostic numeric domain, prevents overflow in moment fit.
_STANDARD_LIMIT = 8.0


def _text(x, name):
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return x


def _sha(x, name):
    if not isinstance(x, str) or len(x) != 64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError(f"{name} must be an exact lowercase SHA256")
    return x


def _integer(x, name, low=0):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or x < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return int(x)


def _number(x, name, low=None, high=None):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        x = float(x)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside finite numeric domain") from exc
    if not math.isfinite(x) or (low is not None and x < low) or (high is not None and x > high):
        raise ValueError(f"{name} outside finite numeric domain")
    return x


def _boolean(x, name, *, missing=False):
    if x is None and missing:
        return None
    if type(x) is not bool:
        raise ValueError(f"{name} must be an explicit bool")
    return x


def _names(values, name):
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, set, frozenset)):
        raise ValueError(f"{name} must be a collection of distinct family names")
    out = tuple(sorted(_text(x, name) for x in values))
    if len(set(out)) != len(out):
        raise ValueError(f"{name} contains duplicates")
    return out


def _feature_names(source):
    return (*_FEATURES, _CA3_FEATURE) if source == "ca3" else _FEATURES


def _features(source, fields):
    """Return vector or honest abstention reason. Extra keys fail closed.

    No IDs beyond response_position, post-Mesh statistics, outcomes, target
    token, teacher flags, or logits can enter. Native status / score semantics
    are only eligibility checks, never fitted categories. Missing values are
    not zero-filled nor inferred from dev/reserve. A CA3 trace-only fallback
    without measured score statistics abstains rather than assuming score 0.
    """
    if fields is None:
        return None, "missing_pretarget_features"
    if not isinstance(fields, Mapping):
        raise ValueError("pretarget features must be a mapping")
    names = _feature_names(source)
    allowed = set(names) | _FEATURE_META | (_CA3_META if source == "ca3" else set())
    if set(fields).difference(allowed):
        raise ValueError("unknown or non-pretarget feature field")
    cue_avail = _boolean(fields.get("cue_available"), "cue_available", missing=True)
    values = {}
    for key in names:
        value = fields.get(key)
        if value is None:
            continue
        if key in ("candidate_count", "selected_count", "response_position"):
            values[key] = _number(_integer(value, key), key, 0, _MAX_VALUE)
        elif key in ("top1_softmax_weight", "normalized_entropy", "cue_norm"):
            # FP32 normalization can be a few ulps above one.
            values[key] = min(1.0, _number(value, key, 0, 1 + 1e-6))
        elif key == _CA3_FEATURE:
            values[key] = float(np.clip(_number(value, key, -1-1e-6, 1+1e-6), -1, 1))
        else:
            values[key] = _number(value, key, 0, _MAX_VALUE)
    for key in ("source_status", "score_semantics", "trace_status"):
        if key in fields and fields[key] is not None and not isinstance(fields[key], str):
            raise ValueError(f"{key} must be a status string")
    if "candidate_count" in values and "selected_count" in values and values["selected_count"] > values["candidate_count"]:
        raise ValueError("selected_count exceeds candidate_count")
    if "cue_norm" in values and cue_avail is not None and cue_avail != (values["cue_norm"] > 0):
        raise ValueError("cue_available contradicts observed cue norm")
    if cue_avail is None or "cue_norm" not in values:
        return None, "source_availability_unobserved"
    if not cue_avail:
        return None, "source_unavailable"
    if set(values) != set(names):
        return None, "missing_pretarget_feature"
    if fields.get("source_status") != "measured_uncalibrated_scores":
        return None, "source_scores_unobserved"
    expected = _CA3_SCORE_SEMANTICS if source == "ca3" else _SCORE_SEMANTICS
    if fields.get("score_semantics") != expected:
        return None, "unsupported_score_semantics"
    if not values["selected_count"] or not values["candidate_count"]:
        raise ValueError("measured scores require selected finite candidates")
    if values["top1_softmax_weight"] <= 0:
        raise ValueError("measured top1 probability must be positive")
    return np.asarray([values[key] for key in names], dtype=np.float64), None


def _outcome(fields):
    if fields is None:
        return None, "missing_outcome"
    if not isinstance(fields, Mapping):
        raise ValueError("outcome must be a mapping or missing")
    names = {"delta_nll_off_minus_on", "delta_rank_off_minus_on",
             "source_improved_nll", "source_improved_rank", "nll_off", "nll_on",
             "rank_off", "rank_on"}
    if set(fields).difference(names):
        raise ValueError("unexpected outcome fields")
    # Validate what actually exists, including nonfinite data on partial rows.
    numbers = {}
    for key in ("nll_off", "nll_on", "delta_nll_off_minus_on"):
        if fields.get(key) is not None:
            numbers[key] = _number(fields[key], key, 0 if key.startswith("nll") else None)
    for key in ("rank_off", "rank_on"):
        if fields.get(key) is not None:
            numbers[key] = _integer(fields[key], key, 1)
    if fields.get("delta_rank_off_minus_on") is not None:
        value = fields["delta_rank_off_minus_on"]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError("delta rank must be integer")
        numbers["delta_rank_off_minus_on"] = int(value)
    for key in ("source_improved_nll", "source_improved_rank"):
        if fields.get(key) is not None:
            numbers[key] = _boolean(fields[key], key)
    if set(numbers) != names:
        return None, "missing_outcome"
    nll_delta = numbers["nll_off"] - numbers["nll_on"]
    rank_delta = numbers["rank_off"] - numbers["rank_on"]
    if (numbers["delta_nll_off_minus_on"] != nll_delta
            or numbers["delta_rank_off_minus_on"] != rank_delta
            or numbers["source_improved_nll"] != (nll_delta > 0)
            or numbers["source_improved_rank"] != (rank_delta > 0)):
        raise ValueError("outcome label contradicts paired values")
    return float(nll_delta > 0), None


@dataclass(frozen=True)
class CalibrationConfig:
    l2: float = .1
    min_train_families: int = 4
    min_dev_families: int = 3
    min_train_rows: int = 12
    min_dev_rows: int = 6
    min_label_families: int = 2
    min_brier_gain: float = .01
    min_log_loss_gain: float = 1e-4

    def __post_init__(self):
        # Exposed for scaled pilot design, with irreducible family floors.
        object.__setattr__(self, "l2", _number(self.l2, "l2", 1e-8, 1e6))
        for key, floor in (("min_train_families", 2), ("min_dev_families", 2),
                           ("min_train_rows", 4), ("min_dev_rows", 4),
                           ("min_label_families", 1)):
            object.__setattr__(self, key, _integer(getattr(self, key), key, floor))
        object.__setattr__(self, "min_brier_gain",
                           _number(self.min_brier_gain, "minimum Brier gain", 0., 1.))
        object.__setattr__(self, "min_log_loss_gain",
                           _number(self.min_log_loss_gain, "minimum log-loss gain", 0.))


@dataclass(frozen=True)
class CalibrationMetrics:
    brier: float
    log_loss: float
    families: int
    rows: int


@dataclass(frozen=True)
class SourceReliabilityModel:
    source: str
    accepted: bool
    status: str
    reason: str
    train_families: tuple[str, ...]
    dev_families: tuple[str, ...]
    train_rows: int
    dev_rows: int
    train_skipped: tuple[tuple[str, int], ...]
    dev_skipped: tuple[tuple[str, int], ...]
    train_prior: float | None = None
    baseline_dev: CalibrationMetrics | None = None
    calibrated_dev: CalibrationMetrics | None = None
    dev_family_wins: int = 0
    mean: tuple[float, ...] = ()
    scale: tuple[float, ...] = ()
    coef: tuple[float, ...] = ()
    intercept: float | None = None

    @property
    def feature_names(self):
        return _feature_names(self.source)


@dataclass(frozen=True)
class GainPrediction:
    gain: float
    status: str
    reason: str


@dataclass(frozen=True)
class ReliabilityCalibration:
    source_anchor_sha256: str
    train_families: tuple[str, ...]
    dev_families: tuple[str, ...]
    reserve_families: tuple[str, ...]
    reserve_rows_ignored: int
    config: CalibrationConfig
    source_models: tuple[SourceReliabilityModel, ...]

    @property
    def accepted_sources(self):
        return tuple(m.source for m in self.source_models if m.accepted)

    @property
    def status(self):
        return "accepted_for_research" if self.accepted_sources else "abstained"

    @property
    def production_gate_active(self):
        return False

    def model_for(self, source: str):
        return next((m for m in self.source_models if m.source == source), None)

    def predict(self, source: str, pretarget_features: Mapping,
                *, source_anchor_sha256: str | None = None) -> GainPrediction:
        m = self.model_for(source)
        if m is None:
            return GainPrediction(1., "baseline", "unknown_source")
        if source_anchor_sha256 != self.source_anchor_sha256:
            return GainPrediction(1., "baseline", "source_anchor_unverified_or_mismatch")
        if not m.accepted:
            return GainPrediction(1., "baseline", m.reason)
        try:
            x, reason = _features(source, pretarget_features)
            if reason:
                return GainPrediction(1., "baseline", reason)
            z = _standardize(x, np.asarray(m.mean), np.asarray(m.scale))
            gain = float(_sigmoid(z @ np.asarray(m.coef) + m.intercept))
            if not math.isfinite(gain) or not 0 <= gain <= 1:
                return GainPrediction(1., "baseline", "nonfinite_candidate_gain")
            return GainPrediction(gain, "research_candidate", "pretarget_calibrated")
        except (ValueError, FloatingPointError, TypeError):
            return GainPrediction(1., "baseline", "invalid_pretarget_features")

    def predict_gain(self, source: str, pretarget_features: Mapping,
                     *, source_anchor_sha256: str | None = None) -> float:
        """Research gain only; missing/invalid/rejected/mismatched -> 1."""
        return self.predict(source, pretarget_features,
                            source_anchor_sha256=source_anchor_sha256).gain

    def to_json(self) -> str:
        body = {"schema": MODEL_SCHEMA, **asdict(self),
                "production_gate_active": False, "reserve_payload_examined": False}
        # Canonical checksum detects accidental edits, not cryptographic proof
        # of native provenance or authenticated policy approval.
        body["artifact_sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
        return json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)

    @classmethod
    def from_json(cls, payload: str):
        body = json.loads(payload, object_pairs_hook=_unique_json)
        if not isinstance(body, dict) or set(body) != {
            "schema", "source_anchor_sha256", "train_families", "dev_families",
            "reserve_families", "reserve_rows_ignored", "config", "source_models",
            "production_gate_active", "reserve_payload_examined", "artifact_sha256",
        }:
            raise ValueError("invalid calibration artifact schema")
        digest = _sha(body.pop("artifact_sha256"), "artifact digest")
        if hashlib.sha256(_canonical(body)).hexdigest() != digest:
            raise ValueError("calibration checksum mismatch")
        if (body["schema"] != MODEL_SCHEMA or body["production_gate_active"] is not False
                or body["reserve_payload_examined"] is not False):
            raise ValueError("artifact must be detached and reserve-blind")
        anchor = _sha(body["source_anchor_sha256"], "source anchor")
        train, dev, reserve = _splits(body["train_families"], body["dev_families"],
                                      body["reserve_families"])
        if not isinstance(body["config"], Mapping) or set(body["config"]) != set(CalibrationConfig.__dataclass_fields__):
            raise ValueError("invalid calibration design configuration")
        cfg = CalibrationConfig(**body["config"])
        raw_models = body["source_models"]
        if not isinstance(raw_models, list) or len(raw_models) != len(SOURCES):
            raise ValueError("artifact requires exactly one model per native source")
        models = tuple(_restore_model(raw, cfg, train, dev) for raw in raw_models)
        if tuple(m.source for m in models) != SOURCES:
            raise ValueError("native source identities mismatch")
        return cls(anchor, train, dev, reserve,
                   _integer(body["reserve_rows_ignored"], "ignored rows"), cfg, models)


def _canonical(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def _unique_json(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate serialized calibration key")
        out[key] = value
    return out


def _restore_metrics(body):
    if body is None:
        return None
    if not isinstance(body, dict) or set(body) != {"brier", "log_loss", "families", "rows"}:
        raise ValueError("invalid calibration metrics")
    return CalibrationMetrics(_number(body["brier"], "Brier", 0., 1.),
                              _number(body["log_loss"], "log-loss", 0.),
                              _integer(body["families"], "metric families", 1),
                              _integer(body["rows"], "metric rows", 1))


def _restore_model(raw, cfg, outer_train, outer_dev):
    if not isinstance(raw, dict) or set(raw) != set(SourceReliabilityModel.__dataclass_fields__):
        raise ValueError("invalid source model fields")
    source = raw["source"]
    if source not in SOURCES:
        raise ValueError("invalid native source")
    accepted = _boolean(raw["accepted"], "accepted")
    train, dev = _names(raw["train_families"], "train families"), _names(raw["dev_families"], "dev families")
    if not set(train).issubset(outer_train) or not set(dev).issubset(outer_dev):
        raise ValueError("source model split differs from artifact")
    ntrain, ndev = _integer(raw["train_rows"], "train rows"), _integer(raw["dev_rows"], "dev rows")
    prior = None if raw["train_prior"] is None else _number(raw["train_prior"], "train prior", 0., 1.)
    baseline, candidate = _restore_metrics(raw["baseline_dev"]), _restore_metrics(raw["calibrated_dev"])
    wins = _integer(raw["dev_family_wins"], "dev family wins")
    if wins > len(dev) or len(train) > ntrain or len(dev) > ndev:
        raise ValueError("source receipt count mismatch")

    def skipped(values):
        if not isinstance(values, list):
            raise ValueError("invalid skipped counts")
        out = tuple((_text(v[0], "skip reason"), _integer(v[1], "skip count", 1))
                    for v in values if isinstance(v, list) and len(v) == 2)
        if len(out) != len(values) or len(set(k for k, _ in out)) != len(out):
            raise ValueError("invalid skip counts")
        return out

    def numeric_tuple(key, low=None):
        if not isinstance(raw[key], list):
            raise ValueError("invalid serialized parameter array")
        return tuple(_number(x, key, low) for x in raw[key])

    mean, scale, coef = numeric_tuple("mean"), numeric_tuple("scale", 1e-12), numeric_tuple("coef")
    intercept = None if raw["intercept"] is None else _number(raw["intercept"], "intercept")
    status = _text(raw["status"], "source status")
    reason = _text(raw["reason"], "source reason")
    if (baseline is None) != (candidate is None):
        raise ValueError("incomplete dev assessment")
    if baseline is not None and any(m.rows != ndev or m.families != len(dev)
                                    for m in (baseline, candidate)):
        raise ValueError("dev assessment count mismatch")
    if accepted:
        if (status != "accepted_for_research" or reason != "dev_beats_constant"
                or prior is None or not 0 < prior < 1 or baseline is None
                or not _dev_pass(baseline, candidate, wins, cfg)
                or len(train) < cfg.min_train_families or len(dev) < cfg.min_dev_families
                or ntrain < cfg.min_train_rows or ndev < cfg.min_dev_rows
                or len(mean) != len(_feature_names(source)) or len(mean) != len(scale)
                or len(mean) != len(coef) or intercept is None):
            raise ValueError("accepted model lacks declared admission evidence")
    elif status != "abstained" or any((mean, scale, coef)) or intercept is not None:
        raise ValueError("rejected model must not contain usable coefficients")
    return SourceReliabilityModel(source, accepted, status, reason, train, dev,
                                  ntrain, ndev, skipped(raw["train_skipped"]),
                                  skipped(raw["dev_skipped"]), prior, baseline, candidate, wins,
                                  mean, scale, coef, intercept)


def _splits(train, dev, reserve):
    train, dev, reserve = _names(train, "train family"), _names(dev, "dev family"), _names(reserve, "reserve family")
    sets = tuple(set(x) for x in (train, dev, reserve))
    if not train or not dev or any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("train/dev must be nonempty and all family splits disjoint")
    return train, dev, reserve


def _row_receipt(row, anchor):
    if not isinstance(row, Mapping) or row.get("schema") != PAIR_SCHEMA:
        raise ValueError("expected exact same-target-step pair schema")
    source = row.get("source")
    family = _text(row.get("prompt_group_id"), "prompt group")
    case = _text(row.get("case_id"), "case ID")
    position = _integer(row.get("position"), "response position")
    state = _sha(row.get("pretarget_state_id"), "pretarget state fingerprint")
    if (source not in SOURCES or row.get("group_identity") != "semantic_family"
            or row.get("same_state") is not True or row.get("same_initial_state") is not True
            or row.get("intervention_scope") != "single_target_step_given_shared_prefix"
            or row.get("source_on_condition") != "all_sources"
            or row.get("source_off_condition") != f"all_sources_minus_{source}"):
        raise ValueError("source intervention does not attest semantic-family matched target state")
    if _sha(row.get("source_anchor_sha256"), "row source anchor") != anchor:
        raise ValueError("pair source anchor mismatch")
    capture = row.get("capture")
    if (not isinstance(capture, Mapping) or capture.get("state_id_kind") != "runtime_state_sha256"
            or capture.get("on_restored_state_id") != state
            or capture.get("off_restored_state_id") != state):
        raise ValueError("actual pretarget fingerprint and both restore receipts required")
    on_event = _boolean(capture.get("on_eventful"), "source-on eventful", missing=True)
    off_event = _boolean(capture.get("off_eventful"), "source-off eventful", missing=True)
    return source, family, case, position, state, on_event, off_event


def _weights(families):
    counts = {}
    for family in families:
        counts[family] = counts.get(family, 0) + 1
    return np.asarray([1. / (len(counts) * counts[f]) for f in families])


def _standardize(x, mean, scale):
    return np.clip((x - mean) / scale, -_STANDARD_LIMIT, _STANDARD_LIMIT)


def _sigmoid(z):
    z = np.clip(z, -35., 35.)
    return 1. / (1. + np.exp(-z))


def _metrics(y, p, families):
    w = _weights(families)
    p = np.clip(p, 1e-12, 1. - 1e-12)
    loss = -(y*np.log(p) + (1.-y)*np.log1p(-p))
    return CalibrationMetrics(float(w @ ((p-y)**2)), float(w @ loss),
                              len(set(families)), len(y))


def _fit(x, y, families, l2):
    weights = _weights(families)
    weights /= weights.sum()
    mean = weights @ x
    scale = np.sqrt(weights @ ((x-mean)**2))
    scale = np.where(scale < 1e-12, 1., scale)
    design = np.column_stack((_standardize(x, mean, scale), np.ones(len(x))))
    penalty = np.full(design.shape[1], l2)
    penalty[-1] = 0.  # intercept unpenalized; both labels admitted first.
    prior = float(weights @ y)
    beta = np.zeros(design.shape[1])
    beta[-1] = math.log(prior / (1. - prior))

    def obj(b):
        z = design @ b
        return float(weights @ (np.logaddexp(0., z) - y*z) + .5 * penalty @ (b*b))

    # Deterministic damped Newton. Unlike re-fitting on dev, this uses only
    # train feature moments/labels with a predeclared L2.
    for _ in range(100):
        p = _sigmoid(design @ beta)
        grad = design.T @ (weights * (p-y)) + penalty*beta
        if np.max(np.abs(grad)) < 1e-8:
            return mean, scale, beta, prior
        hessian = design.T @ ((weights*p*(1.-p))[:, None] * design) + np.diag(penalty)
        step = np.linalg.solve(hessian, grad)
        old = obj(beta)
        rate = 1.
        for _ in range(30):
            candidate = beta - rate*step
            if np.isfinite(candidate).all() and obj(candidate) <= old - 1e-4*rate*float(grad @ step):
                beta = candidate
                break
            rate *= .5
        else:
            raise ArithmeticError("logistic line search did not converge")
    raise ArithmeticError("logistic iteration budget exhausted")


def _dev_pass(base, model, family_wins, cfg):
    return (base.brier - model.brier > cfg.min_brier_gain
            and base.log_loss - model.log_loss > cfg.min_log_loss_gain
            and family_wins > model.families / 2)


def _class_families(rows, n):
    return {f for _, y, f in rows if y == n}


def _fit_source(source, train_rows, dev_rows, train_skipped, dev_skipped, cfg):
    train_fams = tuple(sorted({r[2] for r in train_rows}))
    dev_fams = tuple(sorted({r[2] for r in dev_rows}))
    info = {"source": source, "accepted": False, "status": "abstained",
            "train_families": train_fams, "dev_families": dev_fams,
            "train_rows": len(train_rows), "dev_rows": len(dev_rows),
            "train_skipped": tuple(sorted(train_skipped.items())),
            "dev_skipped": tuple(sorted(dev_skipped.items()))}

    def stop(reason, **metrics):
        return SourceReliabilityModel(reason=reason, **(info | metrics))

    if len(train_fams) < cfg.min_train_families or len(train_rows) < cfg.min_train_rows:
        return stop("insufficient_independent_train_evidence")
    if len(dev_fams) < cfg.min_dev_families or len(dev_rows) < cfg.min_dev_rows:
        return stop("insufficient_independent_dev_evidence")
    if any(len(_class_families(train_rows, y)) < cfg.min_label_families for y in (0., 1.)):
        return stop("insufficient_train_label_family_variation")
    if any(len(_class_families(dev_rows, y)) < cfg.min_label_families for y in (0., 1.)):
        return stop("insufficient_dev_label_family_variation")
    x = np.stack([r[0] for r in train_rows])
    y = np.asarray([r[1] for r in train_rows])
    dx = np.stack([r[0] for r in dev_rows])
    dy = np.asarray([r[1] for r in dev_rows])
    families = [r[2] for r in train_rows]
    eval_fams = [r[2] for r in dev_rows]
    # No feature variation -> any fitted explanation reduces to constant.
    if not np.any(np.ptp(x, axis=0) > 1e-12):
        return stop("no_pretarget_feature_variation")
    try:
        mean, scale, beta, prior = _fit(x, y, families, cfg.l2)
        predictions = _sigmoid(_standardize(dx, mean, scale) @ beta[:-1] + beta[-1])
        baseline_p = np.full(len(dy), prior)
        baseline = _metrics(dy, baseline_p, eval_fams)
        measured = _metrics(dy, predictions, eval_fams)
        wins = 0
        for fam in dev_fams:
            idx = np.array([f == fam for f in eval_fams])
            wins += int(np.mean((predictions[idx]-dy[idx])**2) <
                        np.mean((baseline_p[idx]-dy[idx])**2))
    except (ArithmeticError, np.linalg.LinAlgError, FloatingPointError):
        return stop("train_solver_abstained")
    evidence = {"train_prior": prior, "baseline_dev": baseline, "calibrated_dev": measured,
                "dev_family_wins": wins}
    if not _dev_pass(baseline, measured, wins, cfg):
        return stop("dev_did_not_beat_constant", **evidence)
    return stop("dev_beats_constant", **evidence, accepted=True, status="accepted_for_research",
                mean=tuple(map(float, mean)), scale=tuple(map(float, scale)),
                coef=tuple(map(float, beta[:-1])), intercept=float(beta[-1]))


def fit_source_reliability(rows: Sequence[Mapping], *, source_anchor_sha256: str,
                           train_families: Sequence[str], dev_families: Sequence[str],
                           reserve_families: Sequence[str] = (), l2: float = .1,
                           config: CalibrationConfig | None = None):
    """Fit isolated per-source logistic regressions on train families only.

    Input is the output of build_target_step_source_pairs plus:
      case_id: explicit prompt/case identity (families may contain paraphrases)
      source_anchor_sha256: combined native state + source code identity
      capture: {state_id_kind: "runtime_state_sha256",
                on_restored_state_id: pretarget_state_id,
                off_restored_state_id: pretarget_state_id,
                on_eventful: bool|None, off_eventful: bool|None}
    The capture owner must compute each real pretarget SHA and verify BOTH
    restores; a legacy hash of case ID or seed is not actual state evidence.

    All rows must have declared disjoint semantic families. Reserve rows'
    provenance metadata is validated but their features/outcomes are never
    inspected, scored, used in standardization, model fit or acceptance.
    Missing/zero/eventless rows are counted as abstentions, not fake labels.
    Dev acceptance requires adequate family and class variation, beating a
    train-prior constant in BOTH family-balanced Brier and log-loss plus
    majority family wins. This is not a statistical or production guarantee.
    """
    anchor = _sha(source_anchor_sha256, "source anchor")
    train, dev, reserve = _splits(train_families, dev_families, reserve_families)
    if config is not None and not isinstance(config, CalibrationConfig):
        raise ValueError("config must be CalibrationConfig")
    if config is not None and l2 != .1:
        raise ValueError("set L2 in config or pass l2, not both")
    cfg = config if config is not None else CalibrationConfig(l2=l2)
    groups = {f: split for split, fs in (("train", train), ("dev", dev), ("reserve", reserve)) for f in fs}
    data = {(s,k): [] for s in SOURCES for k in ("train", "dev")}
    skipped = {(s,k): {} for s in SOURCES for k in ("train", "dev")}
    seen, case_families, position_states = set(), {}, {}
    reserve_count = 0
    for row in rows:
        source, family, case, pos, state, on_event, off_event = _row_receipt(row, anchor)
        if family not in groups:
            raise ValueError("pair family absent from declared split")
        if case in case_families and case_families[case] != family:
            raise ValueError("case identity reused across semantic families")
        case_families[case] = family
        if (case, pos) in position_states and position_states[(case,pos)] != state:
            raise ValueError("case-position pretarget state differs between sources")
        position_states[(case,pos)] = state
        key = (case, pos, source)
        if key in seen:
            raise ValueError("duplicate case-position-source pair")
        seen.add(key)
        split = groups[family]
        if split == "reserve":
            reserve_count += 1
            continue
        # Validate both admitted and excluded payloads; invalid data differs
        # from explicitly unobserved metrics. Reserve payloads remain unread.
        feature_fields = row.get("features")
        x, f_reason = _features(source, feature_fields)
        position = feature_fields.get("response_position") if feature_fields is not None else None
        if position is not None and _integer(position, "feature position") != pos:
            raise ValueError("pretarget feature position differs from pair")
        y, y_reason = _outcome(row.get("outcome"))
        reason = ("eventfulness_unobserved" if on_event is None or off_event is None else
                  "eventless_pair" if not on_event or not off_event else f_reason or y_reason)
        if reason is not None:
            d = skipped[(source,split)]
            d[reason] = d.get(reason, 0) + 1
        else:
            data[(source,split)].append((case, pos, (x,y,family)))
    # Receipt order (not target/outcome or feature values) controls summation,
    # enabling exact artifact equality when valid input rows are permuted.
    ordered = {key: [r[2] for r in sorted(value, key=lambda row: (row[0], row[1]))]
               for key, value in data.items()}
    models = tuple(_fit_source(s, ordered[(s,"train")], ordered[(s,"dev")],
                               skipped[(s,"train")], skipped[(s,"dev")], cfg) for s in SOURCES)
    return ReliabilityCalibration(anchor, train, dev, reserve, reserve_count, cfg, models)
