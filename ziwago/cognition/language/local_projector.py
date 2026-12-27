"""Streaming local least-squares credit for the existing SLL output synapses."""
from __future__ import annotations

import math
import torch


@torch.no_grad()
def preserve_contrasts(previous, expanded):
    """Constrained ridge optimum for a strict vocabulary extension.

    All old columns must move by the same vector. Since every output has
    the same positive-definite feature Hessian, that vector is exactly the
    mean of their unconstrained updates. New columns remain unconstrained.
    This operates once during training, never on a decoder score.
    """
    if (previous.ndim!=2 or expanded.ndim!=2 or previous.shape[0]!=expanded.shape[0]
            or previous.shape[0]==0 or not 0<previous.shape[1]<expanded.shape[1]
            or not previous.is_floating_point() or previous.dtype!=expanded.dtype
            or previous.device!=expanded.device or not torch.isfinite(previous).all()
            or not torch.isfinite(expanded).all()):
        raise ValueError("Invalid old and extended projectors")
    k=previous.shape[1]
    delta=(expanded[:,:k].double()-previous.double()).mean(dim=1,keepdim=True)
    result=expanded.clone()
    result[:,:k].copy_(previous.double()+delta)
    if not torch.isfinite(result).all():
        raise ValueError("Contrast projection overflow")
    return result


class LocalProjector:
    """Feature covariance and feature/token coincidences, no replay of responses.

    A row is observed only *after* the real forward emitted fresh evidence.
    Solving the regularized normal equations is local to the last projection.
    No decoder exists here, and gradients never enter the physiology.
    """

    def __init__(self, width, token_ids, ridge=1e-3, *, device="cpu"):
        self.ids = tuple(token_ids)
        if len(set(self.ids)) != len(self.ids) or len(self.ids) < 2:
            raise ValueError("Need a unique vocabulary including EOS")
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Positive ridge required")
        self.ridge = ridge
        self.gram = torch.zeros(width, width, dtype=torch.float64, device=device)
        self.cross = torch.zeros(width, len(self.ids), dtype=torch.float64, device=device)
        self.counts = torch.zeros(len(self.ids), dtype=torch.long, device=device)
        self._sorted_ids, self._order = torch.tensor(self.ids, dtype=torch.long, device=device).sort()

    def state_dict(self):
        state = dict(ids=list(self.ids), ridge=self.ridge, gram=self.gram.clone(),
                    cross=self.cross.clone(), counts=self.counts.clone())
        if hasattr(self,"retention"):
            state["retention"] = {k:v.clone() if isinstance(v,torch.Tensor) else v
                                  for k,v in self.retention.items()}
        if hasattr(self, "trainable_rows"):
            state["conditional"] = {"anchor": self.anchor.clone(),
                                    "mask": self.trainable_rows.clone()}
        return state

    def export_compact_state(self):
        """Lossless sparse sufficient-statistics snapshot (Deep Research V #20).

        Stores only observed token columns (``counts > 0``) instead of the dense
        ``[width, n_vocab]`` cross-product matrix (~25x-100x smaller when active
        vocabulary is sparse). Raises if an unsupported column carries nonzero mass.
        """
        if hasattr(self, "retention") or hasattr(self, "trainable_rows"):
            raise ValueError("only unconstrained sufficient statistics can be compacted")
        active = torch.nonzero(self.counts > 0, as_tuple=False).flatten()
        absent = self.counts == 0
        if bool(self.cross[:, absent].ne(0).any()):
            raise ValueError("unsupported column has nonzero sufficient statistic")
        return {
            "schema": "ziwago.local-projector-compact.v1",
            "ids": list(self.ids),
            "ridge": float(self.ridge),
            "gram": self.gram.detach().cpu().clone(),
            "active_columns": active.detach().cpu().clone(),
            "cross_support": self.cross[:, active].detach().cpu().clone(),
            "counts_support": self.counts[active].detach().cpu().clone(),
        }

    @classmethod
    def from_compact_state(cls, loop, state, *, device="cpu", pending=False):
        """Restore a ``LocalProjector`` losslessly from ``export_compact_state()``."""
        if not isinstance(state, dict) or state.get("schema") != "ziwago.local-projector-compact.v1":
            raise ValueError("invalid compact projector schema")
        ids = tuple(state["ids"])
        width = int(state["gram"].shape[0])
        active = state["active_columns"].to(dtype=torch.long)
        if active.ndim != 1 or (active.numel() and (int(active.min()) < 0 or int(active.max()) >= len(ids))):
            raise ValueError("invalid compact active_columns indices")
        if active.numel() != len(set(active.tolist())):
            raise ValueError("duplicate active_columns in compact projector state")
        cross_sup = state["cross_support"]
        counts_sup = state["counts_support"]
        if (cross_sup.shape != (width, active.numel()) or counts_sup.shape != (active.numel(),)
                or (counts_sup <= 0).any() or not torch.isfinite(cross_sup).all()):
            raise ValueError("invalid compact projector support tensors")
        dense_cross = torch.zeros(width, len(ids), dtype=cross_sup.dtype)
        dense_counts = torch.zeros(len(ids), dtype=counts_sup.dtype)
        if active.numel():
            dense_cross[:, active] = cross_sup
            dense_counts[active] = counts_sup
        dense_state = {
            "ids": list(ids),
            "ridge": state["ridge"],
            "gram": state["gram"],
            "cross": dense_cross,
            "counts": dense_counts,
        }
        return cls.resume(loop, dense_state, device=device, pending=pending)

    def restrict_rows(self, anchor, trainable):
        """Fit only the eligible input synapses. All output tokens still compete.

        Immutable rows explain part of the target. Their cross-covariance with
        eligible rows must be subtracted before solving the local system.
        """
        if (hasattr(self, "retention") or hasattr(self, "trainable_rows")
                or not isinstance(anchor, torch.Tensor) or not isinstance(trainable, torch.Tensor)
                or anchor.shape != self.cross.shape or not anchor.is_floating_point()
                or not torch.isfinite(anchor).all() or trainable.dtype != torch.bool
                or trainable.shape != (len(self.gram),) or not trainable.any() or trainable.all()):
            raise ValueError("Invalid or conflicting readout subspace")
        self.anchor = anchor.detach().cpu().clone()
        self.trainable_rows = trainable.detach().cpu().clone()

    def retain(self, previous, old_ids, features, targets):
        """Bind verified events in the previous vocabulary before a local commit."""
        from .selective_projector import references
        prefix=tuple(old_ids)
        if (hasattr(self,"retention") or hasattr(self,"trainable_rows") or self.ids[:len(prefix)]!=prefix
                or previous.shape!=(len(self.gram),len(prefix))):
            raise ValueError("Incompatible or already protected vocabulary")
        labels=torch.tensor([prefix.index(t) for t in targets],dtype=torch.long)
        self.retention=references(previous,features,labels)

    @classmethod
    def resume(cls, loop, state, *, device="cpu", pending=False):
        """Append vocabulary columns without replay. Center only at commit.

        For a new vocabulary of size K, prior rows still contribute the same
        x xᵀ and x one_hot(y)ᵀ. The shared offset changes from 1/K_old to
        1/K, so storing a previously centered cross-product would be wrong.
        """
        old = tuple(state["ids"])
        acc = cls(loop.d_features, loop.token_ids, state["ridge"], device=device)
        if not old or acc.ids[:len(old)] != old:
            raise ValueError("Incompatible historical vocabulary")
        for key, dst in (("gram", acc.gram), ("cross", acc.cross[:, :len(old)]),
                         ("counts", acc.counts[:len(old)])):
            src = state[key]
            if (src.shape != dst.shape or src.dtype != dst.dtype
                    or not torch.isfinite(src).all()):
                raise ValueError(f"Invalid projector statistic {key}")
            dst.copy_(src)
        if ((acc.counts[:len(old)] < (0 if pending else 1)).any()
                or not torch.equal(acc.gram, acc.gram.T)):
            raise ValueError("Invalid historical support or non-symmetric Gram matrix")
        if "retention" in state:
            from .selective_projector import validate
            validate(state["retention"],loop.d_features,len(old))
            acc.retention = {k:v.clone() if isinstance(v,torch.Tensor) else v
                             for k,v in state["retention"].items()}
        if "conditional" in state:
            block = state["conditional"]
            if (not isinstance(block, dict) or set(block) != {"anchor", "mask"}
                    or not isinstance(block["anchor"], torch.Tensor)
                    or block["anchor"].shape != (loop.d_features,len(old))):
                raise ValueError("Damaged conditional readout")
            anchor = torch.nn.functional.pad(block["anchor"], (0, len(acc.ids)-len(old)))
            acc.restrict_rows(anchor, block["mask"])
        return acc

    @torch.no_grad()
    def observe(self, loop, target):
        if tuple(loop.token_ids) != self.ids:
            raise ValueError("SLL vocabulary order changed")
        if not loop.last_spike_nonzero:
            return False
        feature = loop.last_features.detach().to(self.gram)
        if not torch.isfinite(feature).all() or not feature.norm():
            raise ValueError("Missing or non-finite event representation")
        col = self.ids.index(target)
        self.gram.addr_(feature, feature)
        self.cross[:, col].add_(feature)
        self.counts[col] += 1
        return True

    @torch.no_grad()
    def observe_batch(self, features, targets, fresh):
        """One Gram update per block. Never build a [tokens, vocabulary] target."""
        if (features.ndim != 2 or features.shape[1] != len(self.gram)
                or not features.is_floating_point() or targets.dtype != torch.long
                or fresh.dtype != torch.bool or fresh.shape != (len(features),)
                or targets.shape != fresh.shape):
            raise ValueError("Invalid event block")
        # Select before transferring to the accelerator. Eventless labels do
        # not have to belong to the trained vocabulary.
        x = features[fresh.to(features.device)].to(self.gram)
        if not len(x):
            return 0
        y = targets[fresh.to(targets.device)].to(self.counts)
        ix = torch.searchsorted(self._sorted_ids, y).clamp_max(len(self.ids)-1)
        if not ((self._sorted_ids[ix] == y).all() & torch.isfinite(x).all()
                & x.ne(0).any(dim=1).all()):
            raise ValueError("Unknown BPE label or invalid fresh event")
        columns = self._order[ix]
        g = x.T @ x
        if not torch.isfinite(g).all():
            raise ValueError("Non-finite Gram increment")
        # Preserve the exact symmetric state invariant across BLAS backends.
        self.gram.add_(g.tril() + g.tril(-1).T)
        self.cross.index_add_(1, columns, x.T)
        self.counts.index_add_(0, columns, torch.ones_like(columns))
        return len(x)

    @torch.no_grad()
    def retract(self, features, targets):
        """Subtract one authenticated teaching episode, without replaying it.

        A training client must bind the receipt to the active episode first.
        Counts alone cannot prove membership. Commit still requires support
        for every column after the replacement has been observed.
        """
        if (features.ndim != 2 or not features.is_floating_point()
                or not targets or features.shape != (len(targets), self.gram.shape[0])):
            raise ValueError("Invalid episode feature shape")
        x = features.detach().to(self.gram)
        if not torch.isfinite(x).all() or not (x.norm(dim=1) > 0).all():
            raise ValueError("Invalid episode features")
        cols = torch.tensor([self.ids.index(tid) for tid in targets], dtype=torch.long,
                            device=self.counts.device)
        counts = torch.bincount(cols, minlength=len(self.ids))
        if (counts > self.counts).any():
            raise ValueError("Retraction exceeds active token support")
        gram = self.gram - x.T @ x
        cross = self.cross.index_add(1, cols, -x.T)
        if not torch.isfinite(gram).all() or not torch.isfinite(cross).all():
            raise ValueError("Non-finite retraction")
        self.gram.copy_(gram)
        self.cross.copy_(cross)
        self.counts.sub_(counts)

    @torch.no_grad()
    def solve_support(self, block_size=1024):
        """Exact folded full-vocabulary solution for an unconstrained frozen epoch.

        For every absent token, C[:,j] is zero and the centered right-hand
        side is -mean(C). Factor once and solve that shared column once.
        No position or vocabulary mask is used by the live SLL.
        """
        if (hasattr(self, "trainable_rows") or hasattr(self, "retention")
                or type(block_size) is not int or block_size < 1
                or (self.counts < 0).any() or not self.counts.any()):
            raise ValueError("Invalid or constrained support fit")
        active = self.counts.nonzero().flatten()
        gram = self.gram.clone()
        gram.diagonal().add_(self.ridge)
        factor = torch.linalg.cholesky(gram)
        mean = self.cross.mean(dim=1, keepdim=True)
        common = torch.cholesky_solve(-mean, factor).float()
        fitted = torch.empty(len(gram), len(active), device=gram.device, dtype=torch.float32)
        for start in range(0, len(active), block_size):
            sl = slice(start, start + block_size)
            rhs = self.cross.index_select(1, active[sl]) - mean
            fitted[:, sl].copy_(torch.cholesky_solve(rhs, factor))
        if not (torch.isfinite(fitted).all() and torch.isfinite(common).all()):
            raise ValueError("Non-finite folded projection")
        return active, fitted, common

    @torch.no_grad()
    def commit(self, loop, *, block_size=None, require_full_support=True):
        if (tuple(loop.token_ids) != self.ids or not self.counts.any()
                or (require_full_support and not (self.counts > 0).all())):
            raise ValueError("Incomplete token support or different decoder layout")
        if block_size is not None and (type(block_size) is not int or block_size < 1):
            raise ValueError("Invalid projector block size")
        gram = self.gram.clone()
        gram.diagonal().add_(self.ridge)
        mean = self.cross.mean(dim=1, keepdim=True)
        if hasattr(self, "trainable_rows"):
            free = self.trainable_rows.to(gram.device)
            rhs = (self.cross[free] - mean[free]) - self.gram[free][:,~free] @ self.anchor.to(gram)[~free]
            fit = torch.cholesky_solve(rhs,torch.linalg.cholesky(gram[free][:,free]))
            weights = self.anchor.to(loop.w_projector).clone()
            weights[free.to(weights.device)] = fit.to(weights)
        else:
            factor = torch.linalg.cholesky(gram)
            size = block_size or len(self.ids)
            weights = loop.w_projector.new_empty(self.cross.shape)
            for start in range(0, len(self.ids), size):
                sl = slice(start, start + size)
                weights[:, sl].copy_(torch.cholesky_solve(self.cross[:, sl] - mean, factor))
        if hasattr(self,"retention"):
            from .selective_projector import project
            weights,self.last_retention = project(weights,self.retention)
        if not torch.isfinite(weights).all() or weights.shape != loop.w_projector.shape:
            raise ValueError("Invalid local update")
        loop.w_projector.copy_(weights)
