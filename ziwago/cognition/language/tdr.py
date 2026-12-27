"""Candidate-first token retrieval (TDR) for the language readout.

The index is derived from encoder-owned token codes and the active vocabulary.
Pool A scores SDR overlap through an inverted index; pool B scores cosine
similarity in the encoder's cortical projection space. A full pool reproduces
the original scorer; a truncated pool is reported, never silently substituted.
"""
from __future__ import annotations

import math
from itertools import chain

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


@dataclass
class CandidateProposal:
    cols: List[int]
    tokens: List[int]
    report: Dict[str, object]


def _pool_a_reference(inverted, qbits, n, limit):
    counts: Dict[int, int] = {}
    for bit in qbits:
        for col in inverted.get(bit, ()):
            counts[col] = counts.get(col, 0) + 1
    return sorted(counts, key=lambda c: (-counts[c], c))[:limit]


def _pool_a_rank(inverted, qbits, n, limit):
    """Integer histogram + exact tie-aware cutoff; all arrays query-local.

    No derived cache can go stale on vocabulary append/reorder or restore.
    Keep the small-query path and bound transient postings to 16 MB. Both
    paths rank by the original pair (-overlap, column index).
    """
    postings = [inverted.get(bit, ()) for bit in qbits]
    total = sum(map(len, postings))
    if n < 128 or total < 4096 or total > 2_000_000:
        return _pool_a_reference(inverted, qbits, n, limit)
    if not limit:
        return []
    flat = np.fromiter(chain.from_iterable(postings), dtype=np.int64, count=total)
    if flat.min() < 0 or flat.max() >= n:
        return _pool_a_reference(inverted, qbits, n, limit)
    hist = np.bincount(flat, minlength=n)
    positive = np.flatnonzero(hist)
    if len(positive) > limit:
        scores = hist[positive]
        cutoff = np.partition(scores, len(scores) - limit)[len(scores) - limit]
        stronger = positive[scores > cutoff]
        # flatnonzero yields ascending native columns, including cutoff ties.
        tied = positive[scores == cutoff][:limit - len(stronger)]
        positive = np.concatenate((stronger, tied))
    return positive[np.lexsort((positive, -hist[positive]))].tolist()


def _pool_b_rank(sims: torch.Tensor, k: int) -> List[int]:
    """Cosine top-k with deterministic lower-column tie order.

    Use the original topk threshold, resolve all cutoff ties by native
    column order, then stably order the at-most-k admitted columns. Avoid
    sorting the entire vocabulary; nonfinite/malformed legacy inputs keep
    the old topk behavior rather than introducing a new validity policy.
    """
    values, indices = torch.topk(sims, k=k)
    if sims.ndim != 1 or not k or not bool(torch.isfinite(values).all()):
        return indices.tolist()
    cutoff = values[-1]
    stronger = indices[values > cutoff].sort().values
    ties = torch.nonzero(sims == cutoff, as_tuple=False).flatten()
    admitted = torch.cat((stronger, ties[:k - stronger.numel()]))
    order = torch.argsort(sims[admitted], descending=True, stable=True)
    return admitted[order].tolist()


def _pool_c_rank_contributions(token_ids, c_cols, gain, selected_scores):
    """Selected context support only: same actual rank gain as proposal."""
    result = {}
    if gain <= 0.0:
        return result
    for rank, col in enumerate(c_cols):
        token = token_ids[col]
        if token in selected_scores:
            # The legacy pool accepts int-convertible score keys; if aliases
            # occur it adds each rank. Reflect that arithmetic, do not erase
            # earlier contributions or silently change its validity policy.
            result[token] = result.get(token, 0.0) + gain / (rank + 1.0)
    return result


class TokenCandidateIndex:
    def __init__(self, encoder):
        self.encoder = encoder
        self.token_ids: List[int] = []
        self.token_to_col: Dict[int, int] = {}
        self._sdr_bits: List[List[int]] = []
        self._inverted: Dict[int, List[int]] = {}
        self._vsa: Optional[torch.Tensor] = None

    def ensure_vocab(self, token_ids: Sequence[int]) -> None:
        ids = [int(t) for t in token_ids]
        if ids == self.token_ids:
            return
        keep = len(self.token_ids)
        if len(ids) < keep or ids[:keep] != self.token_ids:
            self.token_ids, self.token_to_col = [], {}
            self._sdr_bits, self._inverted, self._vsa = [], {}, None
            keep = 0
        additions = []
        vecs = []
        for col, tid in enumerate(ids[keep:], keep):
            sdr = self.encoder.encode_token_id(tid)
            bits = [int(b) for b in torch.nonzero(sdr > 0.0).flatten().tolist()]
            vec = self.encoder.project_token_to_cortex(tid).detach().float()
            vecs.append(F.normalize(vec, p=2, dim=0))
            additions.append((col, tid, bits))
        if vecs:
            mat = torch.stack(vecs)
            if self._vsa is None:
                self._vsa = mat
            else:
                if self._vsa.shape[1:] != mat.shape[1:]:
                    raise ValueError(
                        "Token projection dimension changed while extending the TDR index: "
                        f"cached {tuple(self._vsa.shape[1:])}, new {tuple(mat.shape[1:])}"
                    )
                if self._vsa.device != mat.device:
                    self._vsa = self._vsa.to(device=mat.device)
                self._vsa = torch.cat((self._vsa, mat), dim=0)
        self.token_ids = ids
        for col, tid, bits in additions:
            self._sdr_bits.append(bits)
            for bit in bits:
                self._inverted.setdefault(bit, []).append(col)
            self.token_to_col[tid] = col

    def _query_bits(self, prefix: Sequence[int]) -> List[int]:
        bits = set()
        for tid in prefix:
            t = int(tid)
            col = self.token_to_col.get(t)
            if col is not None:
                bits.update(self._sdr_bits[col])
            else:
                sdr = self.encoder.encode_token_id(t)
                bits.update(int(b) for b in torch.nonzero(sdr > 0.0).flatten().tolist())
        return sorted(bits)

    def propose(
        self,
        q_vec: torch.Tensor,
        prefix: Sequence[int],
        token_ids: Sequence[int],
        *,
        budget: Optional[int] = None,
        pool_a: int = 64,
        pool_b: int = 64,
        pool_c: int = 16,
        pool_c_scores: Optional[Dict[int, float]] = None,
        pool_c_prior: float = 1.0,
        target_token: Optional[int] = None,
        reserved_tokens: Sequence[int] = (),
        capture_pool_provenance: bool = False,
    ) -> CandidateProposal:
        """Build a deterministic shortlist from the enabled candidate pools.

        Reserved tokens are placed first and consume budget in their input
        order. If the budget is smaller than the reserved set, non-reserved
        candidates receive no slots; the report identifies reserved tokens
        that were dropped by the budget.

        Opt-in provenance reports Pool C's positive rank-normalized component
        only for finite context-supported selected tokens. Reserved, dropped,
        zero-gain and merely forced candidates are never given synthetic credit.
        This is a shortlist support receipt, not a decoder-logit attribution.
        """
        if type(capture_pool_provenance) is not bool:
            raise ValueError("capture_pool_provenance must be bool")
        self.ensure_vocab(token_ids)
        n = len(self.token_ids)
        report: Dict[str, object] = {
            "enabled": True, "vocabulary_size": n, "budget": budget,
            "pool_a_budget": int(pool_a), "pool_b_budget": int(pool_b),
            "pool_c_budget": int(pool_c),
            "pool_c_prior": float(pool_c_prior),
            "pool_a_candidates": 0, "pool_b_candidates": 0,
            "pool_c_candidates": 0, "pool_c_selected": 0,
            "pool_c_top_tokens": [], "pool_c_argmax_changed": False,
            "context_scores": {},
            "union_candidates": 0, "selected_candidates": 0,
            "forced_target": 0, "query_bits": 0, "mode": "candidate_pool",
            "reserved_requested": [], "reserved_selected": [], "reserved_dropped": [],
            "reason": "ok",
        }
        if capture_pool_provenance:
            report["pool_c_rank_contributions"] = {}
        if n == 0:
            report.update(mode="empty", reason="empty_vocabulary")
            return CandidateProposal([], [], report)
        q = F.normalize(q_vec.detach().float(), p=2, dim=0)
        qbits = self._query_bits(prefix)
        report["query_bits"] = len(qbits)
        pool_c_items = []
        if pool_c_scores and int(pool_c) > 0:
            multiplier = max(0.0, min(4.0, float(pool_c_prior)))
            pool_c_items = sorted(
                ((self.token_to_col[int(token)], float(score) * multiplier)
                 for token, score in pool_c_scores.items()
                 if int(token) in self.token_to_col and float(score) > 0.0),
                key=lambda item: (-item[1], item[0]),
            )[:max(0, int(pool_c))]
        c_cols = [col for col, _ in pool_c_items]

        report["pool_c_candidates"] = len(c_cols)
        report["pool_c_top_tokens"] = [self.token_ids[col] for col in c_cols[:8]]
        reserved = list(dict.fromkeys(self.token_to_col[t] for t in reserved_tokens
                                      if t in self.token_to_col))
        report["reserved_requested"] = [self.token_ids[c] for c in reserved]
        target_col = (self.token_to_col.get(int(target_token))
                      if target_token is not None else None)
        if not qbits and float(q.norm()) == 0.0 and not c_cols and not reserved and target_col is None:
            cols = sorted(reserved if budget is None else reserved[:max(0, int(budget))])
            tokens = [self.token_ids[c] for c in cols]
            report.update(mode="reserved_only" if cols else "empty", reason="no_query_signal",
                          selected_candidates=len(cols), selected_tokens=tokens,
                          reserved_selected=tokens,
                          reserved_dropped=[self.token_ids[c] for c in reserved if c not in cols])
            return CandidateProposal(cols, tokens, report)

        # Candidate pruning and contextual addressing are separate decisions.
        # Even when every readout column fits within the budget, compute its
        # query support so the full candidate set can still condition the mesh.
        a_cols = _pool_a_rank(self._inverted, qbits, n, max(0, int(pool_a)))
        b_cols: List[int] = []
        if int(pool_b) > 0 and self._vsa is not None and float(q.norm()) > 0.0:
            sims = self._vsa @ q.to(device=self._vsa.device)
            b_cols = _pool_b_rank(sims, min(int(pool_b), n))
        rank_weight: Dict[int, float] = {col: float("inf") for col in reserved}
        c_gain = max(0.0, min(4.0, float(pool_c_prior)))
        for cols, gain in ((c_cols, c_gain), (a_cols, 1.0), (b_cols, 1.0)):
            for rank, col in enumerate(cols):
                rank_weight[col] = rank_weight.get(col, 0.0) + gain / (rank + 1.0)
        report.update(pool_a_candidates=len(a_cols), pool_b_candidates=len(b_cols))
        if budget is None or int(budget) >= n:
            report.update(mode="full", selected_candidates=n,
                          selected_tokens=list(self.token_ids),
                          union_candidates=len(set(reserved + c_cols + a_cols + b_cols)),
                          pool_c_selected=len(c_cols),
                          reserved_selected=[self.token_ids[c] for c in reserved],
                          reserved_dropped=[],
                          context_scores={
                              self.token_ids[col]: float(score)
                              for col, score in rank_weight.items()
                              if col not in set(reserved)
                              and math.isfinite(float(score))
                              and float(score) > 0.0
                          })
            if capture_pool_provenance:
                report["pool_c_rank_contributions"] = _pool_c_rank_contributions(
                    self.token_ids, c_cols, c_gain, report["context_scores"])
            return CandidateProposal(list(range(n)), list(self.token_ids), report)
        union = list(dict.fromkeys(reserved + c_cols + a_cols + b_cols))
        report.update(pool_a_candidates=len(a_cols), pool_b_candidates=len(b_cols),
                      union_candidates=len(union))
        forced_col = target_col
        forced_target = False
        if forced_col is not None and forced_col not in union:
            union.append(forced_col)
            forced_target = True
        limit = max(0, int(budget))
        reserved_set = set(reserved)
        if len(union) > limit:
            # Preserve explicit episode evidence, then rank the overlapping
            # sources by rank-normalized support. A single large raw score
            # from one pool cannot erase another source just because units differ.
            kept = sorted((col for col in union if col not in reserved_set),
                          key=lambda col: (-rank_weight.get(col, 0.0), col))
            union = list(reserved[:limit]) + kept[:max(0, limit - len(reserved))]
            if limit and forced_col is not None and forced_col not in union:
                if union:
                    union[-1] = forced_col
                else:
                    union.append(forced_col)
                forced_target = True
        cols = sorted(union)
        report["forced_target"] = int(
            forced_target and forced_col is not None and forced_col in cols)
        report["pool_c_selected"] = sum(col in cols for col in c_cols)
        report["reserved_selected"] = [self.token_ids[c] for c in reserved if c in cols]
        report["reserved_dropped"] = [self.token_ids[c] for c in reserved if c not in cols]
        report["selected_candidates"] = len(cols)
        report["selected_tokens"] = [self.token_ids[c] for c in cols]
        report["context_scores"] = {
            self.token_ids[col]: float(rank_weight[col])
            for col in cols
            if col not in set(reserved)
            and math.isfinite(float(rank_weight.get(col, 0.0)))
            and float(rank_weight.get(col, 0.0)) > 0.0
        }
        if not cols:
            report.update(mode="empty", reason="empty_candidate_pool")
        if capture_pool_provenance:
            report["pool_c_rank_contributions"] = _pool_c_rank_contributions(
                self.token_ids, c_cols, c_gain, report["context_scores"])
        return CandidateProposal(cols, [self.token_ids[c] for c in cols], report)
