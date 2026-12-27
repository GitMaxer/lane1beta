"""Budgeted local Fisher importance and anchor regularization.

No global backprop: the score gradient of a local categorical scorer is
g_rv = a * d_r * (1[y=v] - p_v). Importance is an exponentially weighted
estimate of g^2 over observed active synapses; anchors are captured when an
entry first becomes important. Storage is capped and evictions are reported.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch

from .local_observation import LocalObservation


class SparseFisherAnchor:
    def __init__(self, max_entries: int = 4096, decay: float = 0.9):
        if int(max_entries) <= 0 or not math.isfinite(decay) or not 0.0 <= decay < 1.0:
            raise ValueError("max_entries must be positive and decay in [0, 1).")
        self.max_entries = int(max_entries)
        self.decay = float(decay)
        self.fisher: Dict[Tuple[int, int], float] = {}
        self.anchor: Dict[Tuple[int, int], float] = {}
        self.observations = 0
        self.evicted_entries = 0

    @staticmethod
    def score_gradient(d_rows: torch.Tensor, error: torch.Tensor, a: float) -> torch.Tensor:
        return float(a) * d_rows.detach().float().unsqueeze(1) * error.detach().float().unsqueeze(0)

    @staticmethod
    def conditional_fisher(d_rows: torch.Tensor, probs: torch.Tensor, a: float) -> torch.Tensor:
        drive = (float(a) * d_rows.detach().float()).square().unsqueeze(1)
        p = probs.detach().float().unsqueeze(0)
        return drive * p * (1.0 - p)

    def observe(self, w: torch.Tensor, d_rows: torch.Tensor, error: torch.Tensor, a: float,
                rows: Sequence[int], target_col: int, top_columns: int = 32) -> Dict[str, int]:
        """Observe one local categorical update; all scores, drives and weights must be finite."""
        return self.observe_local(LocalObservation(w, d_rows, error, rows, target_col), a, top_columns)

    def observe_local(self, observation: LocalObservation, a: float, top_columns: int) -> Dict[str, int]:
        if not math.isfinite(a):
            raise ValueError("Scale must be finite.")
        w, d_rows, error = observation.weights, observation.drive, observation.error
        rows_t = observation.rows
        if not rows_t.numel():
            return {"selected": 0, "evicted": 0}
        cols = observation.columns(top_columns)
        g = self.score_gradient(d_rows, error[cols], a)
        flat = g.abs().flatten()
        keep = min(self.max_entries, flat.numel())
        sel = torch.topk(flat, k=keep).indices
        row_sel = rows_t[sel // cols.numel()]
        col_sel = cols[sel % cols.numel()]
        g_sel = g.flatten()[sel]
        added = 0
        selected_weights = w.detach()[row_sel, col_sel].tolist()
        selected_gradients = g_sel.tolist()
        # A finite scale/drive can overflow their FP32 product. Do not write
        # an infinite importance value into a persistent protection ledger.
        if not all(math.isfinite(gv) for gv in selected_gradients):
            raise ValueError("Local Fisher gradient overflow.")
        for r, c, gv, weight in zip(row_sel.tolist(), col_sel.tolist(), selected_gradients, selected_weights):
            key = (int(r), int(c))
            value = float(gv) * float(gv)
            old = self.fisher.get(key)
            self.fisher[key] = value if old is None else self.decay * old + (1.0 - self.decay) * value
            if key not in self.anchor:
                self.anchor[key] = float(weight)
                added += 1
        self.observations += 1
        evicted = 0
        if len(self.fisher) > self.max_entries:
            ordered = sorted(self.fisher.items(), key=lambda kv: kv[1])
            for key, _ in ordered[: len(self.fisher) - self.max_entries]:
                del self.fisher[key]
                self.anchor.pop(key, None)
                evicted += 1
            self.evicted_entries += evicted
        return {"selected": int(keep), "added": added, "evicted": evicted}

    def proximal_pull(self, w: torch.Tensor, eta: float, lambda_reg: float) -> Dict[str, float]:
        if not math.isfinite(eta) or eta < 0 or not math.isfinite(lambda_reg) or lambda_reg < 0:
            raise ValueError("eta and lambda_reg must be finite and nonnegative.")
        applied, max_disp = 0, 0.0
        strength = float(eta) * float(lambda_reg)
        if not math.isfinite(strength):
            raise ValueError("Fisher proximal strength overflow.")
        if strength == 0.0:
            return {"applied": 0, "max_displacement": 0.0}
        with torch.no_grad():
            # Each key owns one distinct contact. Gather only those contacts,
            # preserve Python's double-precision intermediates, scatter once.
            if w.is_contiguous() and w.ndim == 2 and w.dtype in (torch.float32, torch.float64):
                entries = [(r, c, strength * f, self.anchor[(r,c)])
                           for (r,c), f in self.fisher.items() if f > 0.0]
                if not entries:
                    return {"applied": 0, "max_displacement": 0.0}
                rows, cols, gain, anchor = zip(*entries)
                if not all(math.isfinite(x) for x in gain):
                    raise ValueError("Fisher proximal contact gain overflow.")
                if min(rows) >= 0 and min(cols) >= 0:
                    index = torch.tensor((rows, cols), dtype=torch.long, device=w.device)
                    scale, base = torch.tensor((gain, anchor), dtype=torch.float64, device=w.device)
                    old = w[index[0], index[1]].double()
                    new = (old + scale * base) / (1.0 + scale)
                    materialized = new.to(w.dtype)
                    displacement = (new-old).abs().max()
                    if not bool(torch.isfinite(materialized).all() & torch.isfinite(displacement)):
                        # Finite positive gain implies a convex blend. Its
                        # numerator may overflow even though the blend itself
                        # is representable. Rescue only nonfinite results;
                        # ordinary contacts retain the original arithmetic.
                        denominator = 1.0 + scale
                        difference = old - base
                        robust = torch.where(
                            torch.isfinite(difference), base + difference / denominator,
                            old / denominator + (scale / denominator) * base)
                        new = torch.where(torch.isfinite(new), new, robust)
                        materialized = new.to(w.dtype)
                        displacement = (new-old).abs().max()
                        if not bool(torch.isfinite(materialized).all() & torch.isfinite(displacement)):
                            raise ValueError("Fisher proximal result overflow.")
                    w[index[0], index[1]] = materialized
                    return {"applied": len(entries), "max_displacement": float(displacement)}
            staged = []
            for (r, c), importance in self.fisher.items():
                if importance <= 0.0:
                    continue
                anchor = self.anchor[(r, c)]
                old = float(w[r, c].item())
                gain = strength * importance
                if not math.isfinite(gain):
                    raise ValueError("Fisher proximal contact gain overflow.")
                denom = 1.0 + gain
                new = (old + gain * anchor) / denom
                if not math.isfinite(new):
                    difference = old - anchor
                    new = (anchor + difference / denom if math.isfinite(difference)
                           else old / denom + (gain / denom) * anchor)
                if (not math.isfinite(new) or not math.isfinite(new-old)
                        or (w.is_floating_point() and abs(new) > torch.finfo(w.dtype).max)):
                    raise ValueError("Fisher proximal result overflow.")
                staged.append((r, c, new))
                applied += 1
                max_disp = max(max_disp, abs(new - old))
            for r, c, new in staged:
                w[r, c] = new
        return {"applied": applied, "max_displacement": max_disp}

    def refresh_anchor(self, w: torch.Tensor) -> int:
        """Refresh all protected contacts from one bank, or change none."""
        keys = tuple(self.fisher)
        if not keys:
            return 0
        if (not isinstance(w, torch.Tensor) or w.ndim != 2 or w.is_complex()
                or w.layout != torch.strided
                or any(type(r) is not int or type(c) is not int
                       or not 0 <= r < w.shape[0] or not 0 <= c < w.shape[1]
                       for r, c in keys)):
            raise ValueError("Invalid Fisher refresh contact or bank.")
        with torch.no_grad():
            index = torch.tensor(keys, dtype=torch.long, device=w.device)
            values = w[index[:, 0], index[:, 1]].tolist()
        # Validate every value before writing the first anchor. The bounded
        # gather also replaces one host extraction per protected contact.
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Fisher refresh anchors must be finite.")
        self.anchor.update((key, float(value)) for key, value in zip(keys, values))
        return len(keys)

    def telemetry(self) -> Dict[str, object]:
        values = list(self.fisher.values())
        return {
            "entries": len(self.fisher), "max_entries": self.max_entries,
            "observations": self.observations, "evicted_entries": self.evicted_entries,
            "mean_fisher": sum(values) / len(values) if values else 0.0,
            "max_fisher": max(values) if values else 0.0,
        }

    def export_state_dict(self) -> Dict[str, object]:
        return {
            "max_entries": self.max_entries, "decay": self.decay,
            "observations": self.observations, "evicted_entries": self.evicted_entries,
            "fisher": [[r, c, f] for (r, c), f in self.fisher.items()],
            "anchor": [[r, c, a] for (r, c), a in self.anchor.items()],
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        loaded = type(self)(int(state["max_entries"]), float(state["decay"]))
        loaded.observations = int(state.get("observations", 0))
        loaded.evicted_entries = int(state.get("evicted_entries", 0))
        for r, c, f in state["fisher"]:
            key = (r, c)
            if (any(type(i) is not int or i < 0 for i in key)
                    or key in loaded.fisher or not math.isfinite(f) or f < 0):
                raise ValueError("Invalid Fisher contact or importance.")
            loaded.fisher[key] = float(f)
        for r, c, a in state["anchor"]:
            key = (r, c)
            if (any(type(i) is not int or i < 0 for i in key)
                    or key in loaded.anchor or not math.isfinite(a)):
                raise ValueError("Invalid Fisher contact or anchor.")
            loaded.anchor[key] = float(a)
        if loaded.fisher.keys() != loaded.anchor.keys():
            raise ValueError("Fisher importance and anchor contacts must match.")
        if len(loaded.fisher) > loaded.max_entries:
            raise ValueError("Fisher state exceeds its declared budget.")
        self.__dict__.update(loaded.__dict__)
