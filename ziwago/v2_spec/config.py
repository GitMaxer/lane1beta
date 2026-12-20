from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import math
from numbers import Real
from pathlib import Path

import yaml

ASSETS = Path(__file__).with_name("assets")
ROLES = ("START", "SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG", "REL", "BOUNDARY", "EOS")
INPUTS = ("PUNCT", "NP", "VERB", "NEG", "MOD", "PREP", "AUX", "COMP", "OTHER")
ACTIONS = ("STAY", "SWAP", "PUSH", "POP")
CONTENT_ROLES = ("SUBJ", "PRED", "OBJ", "IOBJ", "MOD", "NEG", "REL")
NONE, OTHER = 257, 256
HARD = frozenset((".", "?", "!", ";"))


@dataclass(frozen=True)
class Config:
    version: str = "2.0-implementation.22"
    seed: int = 1
    gamma: float = 10.0
    k_mem: int = 32
    shortlist: int = 64
    d_vsa: int = 256
    d_z: int = 128
    d_embedding: int = 64
    d_event: int = 128
    d_local: int = 64
    d_hidden: int = 256
    d_key_input: int = 146
    d_phi: int = 340
    m: int = 256
    d_max: int = 4
    lambda_min: float = 0.7
    lambda_max: float = 0.95
    lambda_init: float = 0.8
    eta_dep: float = 0.4
    theta_a: float = 0.5
    beta_a: float = 2.0
    rho_rec: float = 0.15
    theta_role: float = 0.5
    kappa_v: float = 0.15
    theta_v: float = 0.5
    beta_eos: float = 8.0
    beta_state: float = 8.0
    beta_len: float = 4.0
    l_max: int = 32
    tau_gumbel: float = 1.0
    eta_r: float = 0.05
    epochs: int = 3
    scheduled_sampling_rate: float = 0.0
    eta_lambda: float = 0.001
    eligibility_window: int = 32
    ff_theta: float = 0.5
    fallback_width: int = 8
    tau_merge: float = 0.98
    tv_merge: float = 0.1
    n_rare: int = 5
    theta_h: float = 1.2
    theta_agree: float = 0.7
    lambda_r: float = 0.5
    lambda_m: float = 0.5
    nprobe: int = 8
    pq_m: int = 16
    pq_bits: int = 8
    recall_min: float = 0.98
    laplace: float = 1.0
    index_backend: str = "ivfpq"
    index_iterations: int = 8
    index_chunk_size: int = 256
    automaton: str = "trained"
    stack_enabled: bool = True
    semantic_enabled: bool = True
    hrr_enabled: bool = True
    depletion: str = "soft"
    eos: str = "soft"
    learning: str = "ce"
    max_steps: int = 128
    bootstrap_n: int = 10000
    bootstrap_seed: int = 2025

    def __post_init__(self):
        for field in fields(self):
            value, default = getattr(self, field.name), field.default
            if isinstance(default, bool):
                valid = isinstance(value, bool)
            elif isinstance(default, int):
                valid = type(value) is int and value >= (0 if field.name in {"seed", "bootstrap_seed"} else 1)
            elif isinstance(default, float):
                valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
            else:
                valid = isinstance(value, str) and bool(value)
            if not valid:
                raise ValueError(f"Invalid {field.name}: {value!r}")
        for name in ("eta_r", "eta_lambda", "beta_a", "beta_eos", "beta_state", "beta_len", "theta_h"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("theta_a", "rho_rec", "theta_role", "theta_v", "tv_merge", "recall_min"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0 <= self.scheduled_sampling_rate <= 1:
            raise ValueError("scheduled_sampling_rate must be in [0, 1]")
        if not -1 <= self.tau_merge <= 1 or not -1 <= self.theta_agree <= 1:
            raise ValueError("Cosine thresholds must be in [-1, 1]")
        if self.gamma <= 0 or self.laplace <= 0:
            raise ValueError("Retrieval sharpness and smoothing must be positive")
        if self.automaton not in {"manual", "trained"}:
            raise ValueError("automaton must be manual or trained")
        if self.index_backend not in {"exact", "ivfpq"}:
            raise ValueError("index_backend must be exact or ivfpq")
        if self.depletion not in {"soft", "hard", "none"} or self.eos not in {"soft", "hard", "none"}:
            raise ValueError("Invalid depletion/EOS mode")
        if self.learning not in {"ce", "eprop", "ff"}:
            raise ValueError("Invalid local learning rule")
        fixed = (self.d_vsa, self.d_z, self.d_embedding, self.d_event, self.d_local,
                 self.d_hidden, self.d_key_input, self.d_phi, self.m, self.d_max)
        if fixed != (256, 128, 64, 128, 64, 256, 146, 340, 256, 4):
            raise ValueError("Tensor dimensions are fixed by the versioned contract")
        if not 0 < self.lambda_min < self.lambda_init < self.lambda_max < 1:
            raise ValueError("Invalid SSM decay bounds")
        if not (0 <= self.lambda_r <= 1 and 0 <= self.lambda_m <= 1):
            raise ValueError("Interpolation weights must be probabilities")
        if self.max_steps < 1 or self.k_mem < 1 or self.shortlist < self.k_mem:
            raise ValueError("Invalid explicit decoding/index budget")
        if self.epochs < 1 or self.eta_dep <= 0 or self.kappa_v <= 0 or self.tau_gumbel <= 0:
            raise ValueError("Learning epochs, rates and temperatures must be positive")
        if self.scheduled_sampling_rate and (self.automaton != "trained" or self.epochs < 2):
            raise ValueError("Scheduled sampling requires a trained automaton and at least two epochs")
        if self.nprobe < 1 or self.index_iterations < 1 or self.index_chunk_size < 1:
            raise ValueError("Index parameters must be positive")
        if self.pq_m != 16 or self.pq_bits != 8:
            raise ValueError("IVFPQ uses 16 subquantizers with 8-bit codes")

    @classmethod
    def load(cls):
        data = yaml.safe_load((ASSETS / "config_v2.0.yaml").read_text(encoding="utf-8"))
        return cls(**data["parameters"])

    def ablation(self, name):
        changes = {
            "full": {}, "A1": {"stack_enabled": False}, "A2": {"semantic_enabled": False},
            "A3": {"depletion": "hard"}, "A4": {"eos": "hard"}, "A5": {"rho_rec": 0.0},
            "A6": {"learning": "eprop"}, "A7": {"learning": "ff"}, "A8": {"index_backend": "exact"},
        }
        if name not in changes:
            raise ValueError(f"Unknown ablation {name!r}")
        return replace(self, **changes[name])

    def report(self):
        data = yaml.safe_load((ASSETS / "config_v2.0.yaml").read_text(encoding="utf-8"))
        return {"parameters": asdict(self), "interpretations": data["interpretations"],
                "assets_sha256": asset_hashes(),
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.glob("*.py"))}}


def asset_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ASSETS.iterdir()) if p.suffix in {"yaml", ".yaml", ".csv"}}
