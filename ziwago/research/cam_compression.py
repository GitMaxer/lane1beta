"""Detached predictive compression / data-efficiency research operators.

These are NumPy reference candidates, not a native Flat reader, writer or
knowledge slot. Arrays and family labels must come from lawful independently
partitioned observations; exact label disjointness cannot prove semantic
independence. Never replace an original trace with a lossy training view.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from hashlib import sha256
from typing import Iterable, Mapping, Sequence

import numpy as np

_MAX_ELEMENTS = 16_777_216
_MAX_WIDTH = 2048
_SPLITS = {"train", "dev", "reserve"}
_METHODS = {"predictive", "pca", "random", "full"}
_OUTCOMES = {"regression", "classification"}


def _matrix(value, name: str) -> np.ndarray:
    a = np.asarray(value)
    if (a.ndim != 2 or not a.shape[0] or not 1 <= a.shape[1] <= _MAX_WIDTH
            or a.size > _MAX_ELEMENTS or a.dtype.kind not in "iuf"):
        raise ValueError(f"{name} must be a nonempty bounded real numeric matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        a = np.array(a, dtype=np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite in float64")
    return a


def _strings(values, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of identifiers")
    try:
        seq = tuple(values)
    except TypeError as e:
        raise ValueError(f"{name} must be a sequence of identifiers") from e
    if any(not isinstance(v, str) or not v.strip() or "\0" in v for v in seq):
        raise ValueError(f"{name} requires nonempty identifiers")
    return seq


def _readonly(a: np.ndarray) -> np.ndarray:
    # A bytes-backed copy prevents accidental writes (including setflags).
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def _finite(result, name):
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite {name}; rescale detached observations explicitly")
    return result


def _threshold(value, name: str, *, optional=False, positive=False):
    if value is None and optional:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.integer, np.floating)):
        raise ValueError(f"Invalid threshold {name}")
    try:
        value = float(value)
    except OverflowError as e:
        raise ValueError(f"Invalid threshold {name}") from e
    if not math.isfinite(value) or value < 0 or (positive and value <= 0):
        raise ValueError(f"Invalid threshold {name}")
    return value


def _classification_targets(y):
    if y.shape[1] == 1:
        if not np.all(np.abs(y) == 1):
            raise ValueError("Binary classification requires signed +/-1 targets")
    elif not np.all((y == 0) | (y == 1)) or not np.all(y.sum(1) == 1):
        raise ValueError("Multiclass targets must be exact one-hot rows")


@dataclass(frozen=True)
class OfflineSplit:
    """Immutable observation matrix plus independent target and family metadata.

    ``protected`` marks rare/evidence-critical rows, not generated assertions.
    Caller must derive these flags and families before fitting. Outcome defaults
    to regression; classification uses binary +/-1 or multiclass one-hot rows.
    """
    name: str
    features: np.ndarray
    targets: np.ndarray
    families: Sequence[str]
    protected: np.ndarray | None = None
    outcome: str = "regression"

    def __post_init__(self):
        if self.name not in _SPLITS or self.outcome not in _OUTCOMES:
            raise ValueError("Unknown split or outcome type")
        x = _matrix(self.features, "features")
        y = _matrix(self.targets, "targets")
        families = _strings(self.families, "families")
        if len(x) != len(y) or len(x) != len(families):
            raise ValueError("Feature, target and family row counts must agree")
        if self.protected is None:
            protected = np.zeros(len(x), dtype=bool)
        else:
            protected = np.asarray(self.protected)
            if protected.dtype != np.bool_ or protected.shape != (len(x),):
                raise ValueError("Protected mask must be exact bool per row")
        if self.outcome == "classification":
            _classification_targets(y)
        object.__setattr__(self, "features", _readonly(x))
        object.__setattr__(self, "targets", _readonly(y))
        object.__setattr__(self, "families", families)
        object.__setattr__(self, "protected", _readonly(protected))

    @property
    def family_ids(self):
        return frozenset(self.families)


def _disjoint(*families):
    seen = set()
    for group in families:
        group = set(group)
        if seen.intersection(group):
            raise ValueError("Semantic family overlap across declared splits")
        seen.update(group)


def _svd(a):
    _finite(a, "SVD input")
    try:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError as e:
        raise ValueError("SVD failed on detached observations") from e
    return _finite(u, "SVD U"), _finite(s, "SVD singular values"), _finite(vt, "SVD V")


def _nonzero(s, shape):
    if not len(s) or s[0] == 0:
        return 0
    return int(np.count_nonzero(s > s[0] * np.finfo(np.float64).eps * max(shape)))


def _span(rows):
    if not len(rows):
        return np.zeros((rows.shape[1], 0))
    _, s, vt = _svd(rows)
    return vt[:_nonzero(s, rows.shape)].T.copy()


def _ridge(x, y, ridge):
    """Mean-centered ridge with empirical mean loss and unpenalized intercept."""
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = _finite(x - xm, "centered features"), _finite(y - ym, "centered targets")
    # Reweight singular values without squaring large scales.
    u, s, vt = _svd(xc / math.sqrt(len(x)))
    root = math.sqrt(ridge)
    small = s <= root
    factor = np.empty_like(s)
    factor[small] = (s[small] / root) / (1.0 + (s[small] / root) ** 2) / root
    factor[~small] = (1.0 / s[~small]) / (1.0 + (root / s[~small]) ** 2)
    w = vt.T @ (factor[:, None] * (u.T @ (yc / math.sqrt(len(x)))))
    return _finite(w, "ridge coefficients"), _finite(ym - xm @ w, "ridge intercept")


def _complete_basis(protected, candidate, fill, rank):
    d = protected.shape[0]
    basis = np.empty((d, rank), dtype=np.float64)
    k = 0
    # Modified Gram-Schmidt with two passes; preserve the protected span first.
    def add(v):
        nonlocal k
        if k == rank:
            return
        v = np.array(v, dtype=np.float64, copy=True)
        if k:
            for _ in range(2):
                v -= basis[:, :k] @ (basis[:, :k].T @ v)
        norm = np.linalg.norm(v)
        if norm <= 1e-10:
            return
        v /= norm
        if v[np.argmax(np.abs(v))] < 0:
            v *= -1
        basis[:, k] = v
        k += 1
    for directions in (protected, candidate, fill):
        for column in directions.T:
            add(column)
            if k == rank:
                break
        if k == rank:
            break
    for j in range(d):
        if k == rank:
            break
        unit = np.zeros(d)
        unit[j] = 1.
        add(unit)
    if k != rank or not np.allclose(basis.T @ basis, np.eye(rank), atol=1e-9, rtol=0):
        raise ValueError("Unable to construct orthonormal candidate basis")
    return basis


@dataclass(frozen=True)
class CompressionModel:
    method: str
    rank: int
    protected_span_rank: int
    mean: np.ndarray
    basis: np.ndarray
    readout: np.ndarray
    intercept: np.ndarray
    train_families: frozenset[str]
    outcome: str

    def encode(self, features):
        x = _matrix(features, "features")
        if x.shape[1] != len(self.mean):
            raise ValueError("Feature coordinate mismatch")
        return _finite((x - self.mean) @ self.basis, "encoded observations")

    def reconstruct(self, features):
        return _finite(self.encode(features) @ self.basis.T + self.mean, "reconstruction")

    def predict(self, features):
        return _finite(self.encode(features) @ self.readout + self.intercept, "predictions")

    @property
    def storage_bytes(self):
        """Detached model arrays only, not checkpoint or native VRAM usage."""
        return sum(a.nbytes for a in (self.mean, self.basis, self.readout, self.intercept))


def fit_compression(train: OfflineSplit, rank: int, *, method: str = "predictive",
                    ridge: float = 1e-4, protect_train: bool = False,
                    seed: int = 0) -> CompressionModel:
    """Fit basis and readout on declared train ONLY. No dev/reserve argument.

    Predictive basis: left singular vectors of train ridge coefficients,
    projected away from explicitly protected train-centered feature span.
    PCA/random are equal-rank controls; any residual predictive rank is filled
    with train PCA directions then canonical unit vectors. Full is rank=d.
    Protecting train span is an algebraic guarantee on those observed rows,
    not a behavioral guarantee for new facts, held-out rows or native Flat.
    """
    if not isinstance(train, OfflineSplit) or train.name != "train":
        raise ValueError("Compression fitting is train-only")
    d = train.features.shape[1]
    if (type(rank) is not int or not 1 <= rank <= d or method not in _METHODS
            or (method == "full" and rank != d) or type(seed) is not int or seed < 0
            or type(protect_train) is not bool):
        raise ValueError("Invalid method, rank, seed or protection option")
    ridge = _threshold(ridge, "ridge", positive=True)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            mean = _finite(train.features.mean(0), "train mean")
            x = _finite(train.features - mean, "centered train features")
            if protect_train and not train.protected.any():
                raise ValueError("Protection requested without attested protected train rows")
            p = _span(x[train.protected]) if protect_train else np.zeros((d, 0))
            if p.shape[1] > rank:
                raise ValueError("Rank insufficient for protected train span")
            xr = x - (x @ p) @ p.T if p.shape[1] else x
            pca = _span(xr)
            if method == "predictive":
                w, _ = _ridge(xr, train.targets, ridge)
                u, s, _ = _svd(w)
                candidate = u[:, :_nonzero(s, w.shape)]
            elif method == "random":
                candidate, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, rank)))
            elif method == "full":
                candidate = np.eye(d)
            else:
                candidate = pca
            basis = _complete_basis(p, candidate, pca, rank)
            if p.shape[1] and np.linalg.norm(p - basis @ (basis.T @ p)) > 1e-8:
                raise ValueError("Protected span did not survive the projection")
            readout, intercept = _ridge(x @ basis, train.targets, ridge)
        except FloatingPointError as e:
            raise ValueError("Compression fit overflowed; rescale explicitly") from e
    return CompressionModel(method, rank, p.shape[1], _readonly(mean), _readonly(basis),
                            _readonly(readout), _readonly(intercept), train.family_ids, train.outcome)


@dataclass(frozen=True)
class DistortionReport:
    split: str
    rows: int
    families: int
    protected_rows: int
    protected_families: int
    task_mse: float
    reconstruction_mse: float
    protected_task_mse: float | None
    protected_projection_mse: float | None
    task_accuracy: float | None
    protected_accuracy: float | None
    raw_feature_bytes: int
    latent_feature_bytes: int
    model_bytes: int
    family_task_mse: float
    family_reconstruction_mse: float
    protected_family_task_mse: float | None
    protected_family_projection_mse: float | None
    family_accuracy: float | None
    protected_family_accuracy: float | None


def _correct(y, pred):
    if y.shape[1] == 1:
        return np.where(pred[:, 0] >= 0, 1., -1.) == y[:, 0]
    return np.argmax(pred, axis=1) == np.argmax(y, axis=1)


def _family_macro(values, families, mask=None):
    """Mean of per-family means (not positions treated as independent samples)."""
    if mask is None:
        mask = np.ones(len(values),dtype=bool)
    groups = {}
    for value, family, keep in zip(values, families, mask):
        if keep:
            groups.setdefault(family, []).append(float(value))
    if not groups:
        return None
    # Divide before summing to prevent sum overflow of large finite values.
    means = [math.fsum(v / len(rows) for v in rows) for rows in groups.values()]
    return math.fsum(v / len(means) for v in means)


def evaluate_compression(model: CompressionModel, dev: OfflineSplit) -> DistortionReport:
    """Evaluate on disjoint dev. Reserve must use evaluate_reserve(selection,...)."""
    if not isinstance(dev, OfflineSplit) or dev.name != "dev":
        raise ValueError("Use dev split for model comparison; reserve is separate")
    return _evaluate(model, dev)


def _evaluate(model, data):
    if not isinstance(model, CompressionModel):
        raise ValueError("Expected fitted detached model")
    _disjoint(model.train_families, data.family_ids)
    if data.outcome != model.outcome or data.targets.shape[1] != len(model.intercept):
        raise ValueError("Outcome coordinate mismatch")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            z = model.encode(data.features)
            p = _finite(z @ model.readout + model.intercept, "predictions")
            rec = _finite(z @ model.basis.T + model.mean, "reconstruction")
            err = _finite((p - data.targets) ** 2, "target distortion")
            dist = _finite((rec - data.features) ** 2, "projection distortion")
            mask = data.protected
            pmse = float(err[mask].mean()) if mask.any() else None
            pdist = float(dist[mask].mean()) if mask.any() else None
            mse = float(err.mean())
            rmse = float(dist.mean())
            erows, drows = err.mean(1), dist.mean(1)
            family_mse = _family_macro(erows, data.families)
            family_dist = _family_macro(drows, data.families)
            pfamily_mse = _family_macro(erows, data.families, mask)
            pfamily_dist = _family_macro(drows, data.families, mask)
        except FloatingPointError as e:
            raise ValueError("Evaluation overflowed; rescale explicitly") from e
    cls = data.outcome == "classification"
    correct = _correct(data.targets,p) if cls else None
    return DistortionReport(data.name, len(z), len(data.family_ids), int(mask.sum()),
                            len({f for f, m in zip(data.families, mask) if m}), mse, rmse,
                            pmse, pdist, float(correct.mean()) if cls else None,
                            float(correct[mask].mean()) if cls and mask.any() else None,
                            data.features.nbytes, z.nbytes, model.storage_bytes, family_mse, family_dist,
                            pfamily_mse, pfamily_dist, _family_macro(correct,data.families) if cls else None,
                            _family_macro(correct,data.families,mask) if cls else None)


@dataclass(frozen=True)
class RankTrial:
    rank: int
    method: str
    report: DistortionReport | None
    admissible: bool
    reason: str


@dataclass(frozen=True)
class RankSelection:
    selected: CompressionModel | None
    trials: tuple[RankTrial, ...]
    train_families: frozenset[str]
    dev_families: frozenset[str]


def select_rank(train: OfflineSplit, dev: OfflineSplit, ranks: Iterable[int], *,
                max_task_mse: float, max_protected_task_mse: float | None = None,
                max_protected_projection_mse: float | None = None,
                min_accuracy: float | None = None,
                min_protected_accuracy: float | None = None,
                max_family_task_mse: float | None = None,
                max_protected_family_task_mse: float | None = None,
                min_family_accuracy: float | None = None,
                min_protected_family_accuracy: float | None = None,
                method: str = "predictive", ridge: float = 1e-4,
                protect_train: bool = False, seed: int = 0) -> RankSelection:
    """Train-only fits; choose minimum dev-admissible rank; retain every result.

    Explicit None means no candidate passed. A missing protected dev subgroup
    cannot pass a supplied protected threshold. No reserve examples are read.
    """
    if (not isinstance(train, OfflineSplit) or train.name != "train"
            or not isinstance(dev, OfflineSplit) or dev.name != "dev"):
        raise ValueError("Rank selection requires train and dev only")
    _disjoint(train.family_ids, dev.family_ids)
    if (train.features.shape[1] != dev.features.shape[1]
            or train.targets.shape[1] != dev.targets.shape[1] or train.outcome != dev.outcome):
        raise ValueError("Train/dev coordinate mismatch")
    max_task = _threshold(max_task_mse, "max_task_mse")
    max_prot = _threshold(max_protected_task_mse, "max_protected_task_mse", optional=True)
    max_proj = _threshold(max_protected_projection_mse, "max_protected_projection_mse", optional=True)
    min_acc = _threshold(min_accuracy, "min_accuracy", optional=True)
    min_prot_acc = _threshold(min_protected_accuracy, "min_protected_accuracy", optional=True)
    max_fam = _threshold(max_family_task_mse, "max_family_task_mse", optional=True)
    max_pfam = _threshold(max_protected_family_task_mse, "max_protected_family_task_mse", optional=True)
    min_fam = _threshold(min_family_accuracy, "min_family_accuracy", optional=True)
    min_pfam = _threshold(min_protected_family_accuracy, "min_protected_family_accuracy", optional=True)
    if any(v is not None and (v > 1 or dev.outcome != "classification")
           for v in (min_acc,min_prot_acc,min_fam,min_pfam)):
        raise ValueError("Accuracy floor requires classification and value in [0,1]")
    if any(v is not None for v in (max_prot, max_proj, min_prot_acc,max_pfam,min_pfam)) and not dev.protected.any():
        raise ValueError("A protected threshold requires observed protected dev rows")
    rank_list = tuple(ranks)
    if (not rank_list or any(type(r) is not int or not 1 <= r <= train.features.shape[1] for r in rank_list)
            or len(set(rank_list)) != len(rank_list) or method not in _METHODS
            or (method == "full" and rank_list != (train.features.shape[1],))
            or type(protect_train) is not bool):
        raise ValueError("Ranks must be unique, valid positive integers")
    if protect_train and not train.protected.any():
        raise ValueError("Protection requested without attested protected train rows")
    ridge = _threshold(ridge, "ridge", positive=True)
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid trainer seed")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            protected_rank = (_span((train.features - train.features.mean(0))[train.protected]).shape[1]
                              if protect_train else 0)
        except FloatingPointError as e:
            raise ValueError("Protected span overflowed; rescale explicitly") from e
    trials, chosen = [], None
    for rank in sorted(rank_list):
        if rank < protected_rank:
            trials.append(RankTrial(rank, method, None, False, "rank_below_protected_span"))
            continue
        candidate = fit_compression(train, rank, method=method, ridge=ridge,
                                    protect_train=protect_train, seed=seed)
        report = evaluate_compression(candidate, dev)
        checks = ((report.task_mse, max_task, "task_mse", False),
                  (report.protected_task_mse, max_prot, "protected_task_mse", False),
                  (report.protected_projection_mse, max_proj, "protected_projection_mse", False),
                  (report.task_accuracy, min_acc, "task_accuracy", True),
                  (report.protected_accuracy, min_prot_acc, "protected_accuracy", True),
                  (report.family_task_mse,max_fam,"family_task_mse",False),
                  (report.protected_family_task_mse,max_pfam,"protected_family_task_mse",False),
                  (report.family_accuracy,min_fam,"family_accuracy",True),
                  (report.protected_family_accuracy,min_pfam,"protected_family_accuracy",True))
        reasons = [name for observed, required, name, minimum in checks
                   if required is not None and (observed is None or
                      (observed < required if minimum else observed > required))]
        passed = not reasons
        trials.append(RankTrial(rank, method, report, passed, "pass" if passed else ",".join(reasons)))
        if passed and chosen is None:
            chosen = candidate
    return RankSelection(chosen, tuple(trials), train.family_ids, dev.family_ids)


def evaluate_reserve(selection: RankSelection, reserve: OfflineSplit) -> DistortionReport:
    """Apply the already-chosen model to reserve; no fit or rank selection."""
    if (not isinstance(selection, RankSelection) or selection.selected is None
            or not isinstance(reserve, OfflineSplit) or reserve.name != "reserve"):
        raise ValueError("Reserve evaluation requires an admissible selected model and reserve data")
    _disjoint(selection.train_families, selection.dev_families, reserve.family_ids)
    return _evaluate(selection.selected, reserve)


@dataclass(frozen=True)
class TrainingExample:
    """Declared train candidate. Costs measured/estimated by caller, not invented.

    ``utility`` and ``conflict`` are independent train-only scores in [0,1].
    The difference becomes the existing curriculum selector's signed utility.
    ``groups`` can include rare-fact families for explicit minimum coverage.
    """
    split: str
    key: str
    family: str
    groups: tuple[str, ...]
    feature: tuple[float, ...]
    cost: float
    utility: float = 0.
    conflict: float = 0.
    uncertainty: float = 0.


def select_training_curriculum(candidates: Iterable[TrainingExample], *, budget: float,
                               max_per_family: int, dev_families: Iterable[str] = (),
                               reserve_families: Iterable[str] = (),
                               min_coverage: Mapping[str, int] | None = None,
                               max_per_group: Mapping[str, int] | None = None,
                               regularization=1., alpha=1., beta=1., gamma=0., delta=1.):
    """Reuse actual Lane1 logdet/cost selector with a train-only provenance gate.

    Known dev/reserve identifiers are used only to reject overlap, never to
    compute utility. Cost and conflict metadata have no native ATP semantics.
    """
    from ziwago.cognition.language.trace_corpus import CurriculumCandidate, select_curriculum
    rows = tuple(candidates)
    if not rows or any(not isinstance(c, TrainingExample) or c.split != "train" for c in rows):
        raise ValueError("Curriculum selection accepts train-only candidates")
    train_ids = _strings((c.family for c in rows), "train families")
    _disjoint(train_ids, _strings(dev_families, "dev families"),
              _strings(reserve_families, "reserve families"))
    converted = []
    for c in rows:
        utility = _threshold(c.utility, "utility")
        conflict = _threshold(c.conflict, "conflict")
        if utility > 1 or conflict > 1:
            raise ValueError("Utility and conflict must be in [0,1]")
        _strings((c.key,), "key")
        groups = _strings(c.groups, "groups")
        feature = _matrix([c.feature], "feature")[0]
        cost = _threshold(c.cost, "cost", positive=True)
        uncertainty = _threshold(c.uncertainty, "uncertainty")
        converted.append(CurriculumCandidate(c.key, c.family, groups, tuple(feature), cost,
                                             utility-conflict, uncertainty))
    picked, details = select_curriculum(converted, budget=budget, max_per_family=max_per_family,
                                         min_coverage=min_coverage, max_per_group=max_per_group,
                                         regularization=regularization, alpha=alpha, beta=beta,
                                         gamma=gamma, delta=delta)
    by_key = {c.key: c for c in rows}
    return tuple(by_key[c.key] for c in picked), details


def archive_exact_events(events: np.ndarray, observed: np.ndarray, *, start_tick: int,
                         source_anchor: bytes, key_period: int = 64):
    """Reuse the existing Wave40 codec; verify exact round-trip before offering blob.

    The byte ratio includes observed masks. This archives binary events, NOT
    lossy semantic latents, arbitrary float states, or native checkpoint owners.
    The caller must pin the source anchor independently.
    """
    from tools.probes.binary_event_codec import encode, decode
    blob = encode(events, observed, start_tick=start_tick, source_anchor=source_anchor,
                  key_period=key_period)
    restored, masks, receipt = decode(blob, start_tick=start_tick, source_anchor=source_anchor)
    if not np.array_equal(restored, events) or not np.array_equal(masks, observed):
        raise ValueError("Binary archive failed its exact round trip")
    raw_bytes = events.nbytes + observed.nbytes
    return blob, {**receipt, "exact_roundtrip": True, "raw_boolean_bytes": raw_bytes,
                  "archive_bytes": len(blob), "ratio": raw_bytes / len(blob)}

# Optional weight-rank frontiers using the existing SLL exact full-vocab scorer.
# Torch imports are deliberately local: NumPy-only compression stays available.
@dataclass(frozen=True)
class SLLRankTrial:
    rank: int
    positions: int
    mean_nll: float
    correct: int
    protected_positions: int
    protected_nll: float | None
    protected_correct: int | None
    factor_bytes: int
    admissible: bool
    reason: str


@dataclass(frozen=True)
class SLLRankSelection:
    selected_rank: int | None
    a: object | None
    b: object | None
    base_sha256: str
    factor_sha256: str | None
    source_anchor: str
    train_families: frozenset[str]
    dev_families: frozenset[str]
    baseline: SLLRankTrial
    trials: tuple[SLLRankTrial, ...]


def _torch_sha256(*tensors):
    import torch
    h = sha256()
    for t in tensors:
        h.update(str((tuple(t.shape), str(t.dtype))).encode("ascii"))
        h.update(memoryview(t.detach().cpu().contiguous().view(dtype=torch.uint8).numpy()))
    return h.hexdigest()


def _sha_string(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Explicit externally pinned source SHA-256 required")
    return value


def _weight_factors(base, a, b):
    import torch
    if (not all(isinstance(t, torch.Tensor) and t.layout == torch.strided
                and t.ndim == 2 and t.dtype in (torch.float32, torch.float64)
                for t in (base, a, b))
            or a.shape[0] != base.shape[0] or b.shape != (a.shape[1], base.shape[1])
            or not 1 <= a.shape[1] <= min(base.shape)
            or base.shape[0] > _MAX_WIDTH or base.numel() > 100_000_000
            or a.numel() + b.numel() > 32_000_000
            or any(t.device != base.device or t.dtype != base.dtype for t in (a, b))
            or any(not bool(torch.isfinite(t).all()) for t in (base, a, b))):
        raise ValueError("Expected bounded finite same-coordinate FP32/FP64 base and low-rank factors")


def _sll_rows(base, features, columns, protected_mask):
    import torch
    if (not isinstance(features, torch.Tensor) or features.layout != torch.strided
            or features.ndim != 2 or not len(features) or features.shape[1] != base.shape[0]
            or features.numel() > _MAX_ELEMENTS or features.dtype != base.dtype
            or features.device != base.device or not bool(torch.isfinite(features).all())
            or not isinstance(columns, torch.Tensor) or columns.shape != (len(features),)
            or columns.dtype != torch.long or columns.device != base.device
            or bool(((columns < 0) | (columns >= base.shape[1])).any())):
        raise ValueError("Expected finite decoder-input rows and exact vocabulary COLUMN IDs")
    if protected_mask is None:
        return torch.zeros(len(features), dtype=torch.bool, device=base.device)
    if (not isinstance(protected_mask, torch.Tensor) or protected_mask.dtype != torch.bool
            or protected_mask.shape != (len(features),) or protected_mask.device != base.device):
        raise ValueError("Expected boolean protected mask on decoder-input device")
    return protected_mask


def _sll_materialize(base, a, b, chunk):
    import torch
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Invalid vocabulary materialization chunk")
    with torch.no_grad(), torch.autocast(device_type=base.device.type, enabled=False):
        w = torch.empty_like(base)
        for start in range(0, base.shape[1], chunk):
            end = min(start + chunk, base.shape[1])
            part = base[:, start:end] + a @ b[:, start:end]
            # Same column normalization principle as NativeLowRankSLL; unlike
            # a clamp-to-epsilon shortcut, refuse tiny nonzero invalid columns.
            norm = part.norm(dim=0)
            if not bool(torch.isfinite(norm).all()) or bool((part.ne(0).any(dim=0) & (norm < 1e-12)).any()):
                raise ValueError("Nonfinite or near-zero nonzero projector column")
            w[:, start:end] = part / torch.where(norm > 0, norm, torch.ones_like(norm))
        if not bool(torch.isfinite(w).all()):
            raise ValueError("Nonfinite projector candidate")
        return w


def _sll_score(rank, features, weight, columns, mask, factor_bytes, chunk,
               *, max_nll=None, min_accuracy=None, max_protected_nll=None,
               min_protected_accuracy=None):
    from ziwago.cognition.language.sll_bulk_objective import score_full_vocab
    report = score_full_vocab(features, weight, columns, chunk)
    protected_n = int(mask.sum())
    if protected_n:
        pm = score_full_vocab(features[mask], weight, columns[mask], chunk)
        pnll, pc = pm['mean_nll'], pm['correct']
    else:
        pnll, pc = None, None
    checks = ((report['mean_nll'], max_nll, "nll", False),
              (report['correct'] / report['positions'], min_accuracy, "accuracy", True),
              (pnll, max_protected_nll, "protected_nll", False),
              (pc / protected_n if protected_n else None, min_protected_accuracy, "protected_accuracy", True))
    reasons = [name for observed, required, name, minimum in checks
               if required is not None and (observed is None or
                   (observed < required if minimum else observed > required))]
    return SLLRankTrial(rank, report['positions'], report['mean_nll'], report['correct'], protected_n,
                        pnll, pc, factor_bytes, not reasons, "pass" if not reasons else ",".join(reasons))


def select_sll_delta_rank(base, a, b, dev_features, dev_columns, *, source_anchor: str,
                          train_families: Iterable[str], dev_families: Iterable[str],
                          ranks: Iterable[int], max_nll: float,
                          min_accuracy: float | None = None, protected_dev_mask=None,
                          max_protected_nll: float | None = None,
                          min_protected_accuracy: float | None = None,
                          chunk: int = 4096) -> SLLRankSelection:
    """Truncate one already-fit train-only SLL delta; evaluate independent dev.

    Reuse existing SLL exact full-vocabulary scoring on caller-supplied
    *decoder_input* coordinates and exact token->column mapping. A small QR/SVD
    core avoids forming dense delta for rank selection. Each tested rank is
    materialized/column-normalized one at a time; model arrays are detached.
    Rank 0 denotes unmodified raw base, not an implicitly normalized copy.
    This is truncation of one fitted candidate, not re-training each rank and
    not a live compatibility/retention proof. No native owner is modified.
    """
    import torch
    _weight_factors(base, a, b)
    source_anchor = _sha_string(source_anchor)
    mask = _sll_rows(base, dev_features, dev_columns, protected_dev_mask)
    train_ids = _strings(train_families, "train families")
    dev_ids = _strings(dev_families, "dev families")
    if not train_ids or len(dev_ids) != len(dev_features):
        raise ValueError("Explicit train family IDs and one dev family per position required")
    _disjoint(train_ids, dev_ids)
    rank_list = tuple(ranks)
    if (not rank_list or any(type(r) is not int or not 0 <= r <= a.shape[1] for r in rank_list)
            or len(set(rank_list)) != len(rank_list) or type(chunk) is not int or chunk < 1):
        raise ValueError("Invalid delta rank frontier or chunk size")
    thresholds = {"max_nll": _threshold(max_nll, "max_nll"),
                  "min_accuracy": _threshold(min_accuracy, "min_accuracy", optional=True),
                  "max_protected_nll": _threshold(max_protected_nll, "max_protected_nll", optional=True),
                  "min_protected_accuracy": _threshold(min_protected_accuracy, "min_protected_accuracy", optional=True)}
    if any(v is not None and v > 1 for v in (thresholds['min_accuracy'], thresholds['min_protected_accuracy'])):
        raise ValueError("Invalid accuracy floor")
    if (max_protected_nll is not None or min_protected_accuracy is not None) and not bool(mask.any()):
        raise ValueError("Protected dev threshold requires observed protected rows")
    base_digest = _torch_sha256(base)
    ab_digest = _torch_sha256(a,b)
    with torch.no_grad(), torch.autocast(device_type=base.device.type, enabled=False):
        baseline = _sll_score(0,dev_features,base,dev_columns,mask,0,chunk,**thresholds)
        # A B = Q_a R_a R_b^T Q_b^T. Work in FP64 for reference stability,
        # then cast factors explicitly into source dtype before scoring.
        qa, ra = torch.linalg.qr(a.detach().to(torch.float64), mode='reduced')
        qb, rb = torch.linalg.qr(b.detach().T.to(torch.float64), mode='reduced')
        u, s, vh = torch.linalg.svd(ra @ rb.T, full_matrices=False)
        if not bool(torch.isfinite(s).all()):
            raise ValueError("Nonfinite low-rank singular spectrum")
        trials = []
        chosen = None
        for rank in sorted(rank_list):
            if rank == 0:
                trial = baseline
                ca = base.new_zeros((base.shape[0],0))
                cb = base.new_zeros((0,base.shape[1]))
            else:
                sqrt_s = s[:rank].sqrt()
                ca = ((qa @ u[:,:rank]) * sqrt_s[None,:]).to(base.dtype)
                cb = (sqrt_s[:,None] * (vh[:rank] @ qb.T)).to(base.dtype)
                w = _sll_materialize(base,ca,cb,chunk)
                trial = _sll_score(rank,dev_features,w,dev_columns,mask,
                                   (ca.numel()+cb.numel())*base.element_size(),chunk,**thresholds)
                del w
            trials.append(trial)
            if trial.admissible and chosen is None:
                chosen = (rank,ca.detach().clone(),cb.detach().clone())
        if _torch_sha256(base) != base_digest or _torch_sha256(a,b) != ab_digest:
            raise RuntimeError("Detached source changed during rank selection")
    rank, ca, cb = chosen if chosen is not None else (None,None,None)
    return SLLRankSelection(rank,ca,cb,base_digest,_torch_sha256(ca,cb) if ca is not None else None,
                            source_anchor,frozenset(train_ids),frozenset(dev_ids),baseline,tuple(trials))


def materialize_selected_sll(base, selection: SLLRankSelection, *, source_anchor: str, chunk=4096):
    """Return a detached candidate only; refuse changed source or selected factors."""
    import torch
    if (not isinstance(base, torch.Tensor) or not isinstance(selection,SLLRankSelection)
            or selection.selected_rank is None or selection.a is None or selection.b is None
            or _sha_string(source_anchor) != selection.source_anchor or _torch_sha256(base) != selection.base_sha256
            or _torch_sha256(selection.a,selection.b) != selection.factor_sha256):
        raise ValueError("No admissible rank or changed source/factors")
    if selection.selected_rank == 0:
        return base.detach().clone()
    _weight_factors(base,selection.a,selection.b)
    return _sll_materialize(base,selection.a,selection.b,chunk)


def evaluate_sll_reserve(base, selection: SLLRankSelection, features, columns, *,
                         source_anchor: str, reserve_families: Iterable[str], protected_mask=None,
                         chunk=4096) -> SLLRankTrial:
    """Evaluate frozen selected rank on reserve; never choose rank on reserve."""
    if not isinstance(selection,SLLRankSelection):
        raise ValueError("Expected fitted rank selection")
    mask = _sll_rows(base,features,columns,protected_mask)
    families = _strings(reserve_families,"reserve families")
    if len(families) != len(features):
        raise ValueError("One reserve family per scored position required")
    _disjoint(selection.train_families,selection.dev_families,families)
    weight = materialize_selected_sll(base,selection,source_anchor=source_anchor,chunk=chunk)
    report = _sll_score(selection.selected_rank,features,weight,columns,mask,
                       (selection.a.numel()+selection.b.numel())*base.element_size(),chunk)
    # No reserve-side acceptance decision; report raw performance only.
    return SLLRankTrial(report.rank,report.positions,report.mean_nll,report.correct,
                        report.protected_positions,report.protected_nll,report.protected_correct,
                        report.factor_bytes,False,"reserve_measurement_only")
