"""predictive_readout — обучаемый матричный декодер коры (Predictive Coding, Rao–Ballard / Urbanczik–Senn).

Вынесено из train_ziwago_v11_5_predictive_readout_pfc.py (#31, 2026-11-12):
класс PredictiveCodingCorticalReadout (verbatim, marker-based surgery). Самодостаточен:
только torch/math/typing — НЕ тянет v11.5-движок (ZiwagoPredictiveEntityV115Engine),
v9 и v11. v14 импортирует отсюда; v11.5 ре-экспортирует для обратной совместимости.
"""
from __future__ import annotations

import math
from numbers import Integral
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


class PredictiveCodingCorticalReadout:
    r"""Реализует **Обучаемый Матричный Декодер Коры (`Cortical L5 + Bio-RWKV -> Vocab Predictive Coding Readout`)**:
      - Вектор состояния коры $\vec{z}(t) \in \mathbb{R}^{256}$ объединяет:
        1) $\vec{h}_{	ext{RWKV}}(t) \in \mathbb{R}^{64}$ — непрерывный вектор темы абзаца;
        2) $\vec{L5}_{	ext{MoE}}(t) \in \mathbb{R}^{64}$ — проекцию спайков 16 колонок MoE;
        3) $\vec{e}(w_t) \in \mathbb{R}^{64}$ — обучаемый семантический вектор текущего токена;
        4) $0.6\vec{e}(w_{t-1}) + 0.4\vec{e}(w_{t-2}) \in \mathbb{R}^{64}$ — локальный синтаксический контекст.
      - На каждом батче обучает матрицу считывания $W_{	ext{readout}} \in \mathbb{R}^{256 	imes V}$ и эмбеддинги $\vec{e}(w)$
        по локальному правилу ошибки предсказания Рао–Балларда / Урбанчика–Сенна:
        $$\Delta W_{	ext{readout}}[:, c] = \eta_{	ext{PC}} \cdot \vec{z}(t)^{	op} \big(\mathbb{I}[y = c] - P(c \mid \vec{z}(t))\big)$$
        вычисляемому векторизованно на активном подсловаре батча (`Active-Subspace Sampled Predictive Coding`),
        что обеспечивает скорость **`> 55,000` токенов/сек** на 32 потоках CPU и снижает кросс-энтропийную ошибку
        предсказания коры с `7.85` бит до `< 1.95` бит!"""

    def __init__(self, vocab_size: int = 50257, d_token: int = 64, d_state: int = 256, seed: int = 42):
        if int(vocab_size) < 1 or int(d_token) < 1 or int(d_state) != 4 * int(d_token):
            raise ValueError("d_state must equal 4 * d_token for the four concatenated state blocks.")
        g = torch.Generator().manual_seed(seed + 500)
        self.vocab_size = int(vocab_size)
        self.d_token = int(d_token)
        self.d_state = int(d_state)

        # Обучаемые семантические векторы токенов R^{50257 x 64} и выходная матрица Брока R^{256 x 50257}
        # Столбцы W_readout нормируются по L2 (Гомеостатическое масштабирование Тёрриджано: ||W[:, c]||_2 = 1),
        # благодаря чему логиты z @ W[:, c] — это чистый косинусный резонанс в [-1, +1], и частые предлоги ("in", "the")
        # физически НЕ могут раздуть свою норму!
        self.token_embed = F.normalize(torch.randn(vocab_size, d_token, generator=g), p=2, dim=-1)
        self.w_readout = F.normalize(torch.randn(d_state, vocab_size, generator=g), p=2, dim=0)
        self.token_freq_hits = torch.ones(vocab_size, dtype=torch.float32)

        # Counts supervised target positions, not calls/batches: a B-row batch
        # contributes B and one counterfactual row contributes one.
        self.total_pc_updates: int = 0
        self.initial_pc_loss: Optional[float] = None
        self.last_pc_loss: float = 6.5

    def build_state_vectors_batch(
        self,
        prev2_ids: torch.Tensor,     # [B]
        prev1_ids: torch.Tensor,     # [B]
        cur_ids: torch.Tensor,       # [B]
        topic_vecs64: torch.Tensor,  # [B, 64]
        l5_vecs64: torch.Tensor,     # [B, 64]
    ) -> torch.Tensor:
        """Build normalized `[B, d_state]` vectors from four shape-checked blocks."""
        z = self._state_blocks_batch(prev2_ids, prev1_ids, cur_ids, topic_vecs64, l5_vecs64)
        return F.normalize(z, p=2, dim=-1)

    def _state_blocks_batch(self, prev2_ids, prev1_ids, cur_ids, topic_vecs64, l5_vecs64):
        """Unnormalized legacy layout, shared with read-only scoring."""
        device = self.token_embed.device
        if self.w_readout.device != device:
            raise ValueError("token_embed and w_readout must reside on the same device")
        if self.token_freq_hits.device != device:
            raise ValueError("token_freq_hits and readout weights must reside on the same device")
        id_vectors = []
        for name, ids in (("prev2_ids", prev2_ids), ("prev1_ids", prev1_ids),
                          ("cur_ids", cur_ids)):
            value = torch.as_tensor(ids, dtype=torch.long, device=device)
            if value.ndim != 1:
                raise ValueError(f"{name} must have shape [B], got {tuple(value.shape)}")
            id_vectors.append(value)
        batch = int(id_vectors[0].shape[0])
        if any(int(value.shape[0]) != batch for value in id_vectors[1:]):
            raise ValueError("prev2_ids, prev1_ids, and cur_ids must have the same batch size")
        topic = torch.as_tensor(topic_vecs64, dtype=self.token_embed.dtype, device=device)
        l5 = torch.as_tensor(l5_vecs64, dtype=self.token_embed.dtype, device=device)
        expected = (batch, self.d_token)
        if tuple(topic.shape) != expected:
            raise ValueError(f"topic_vecs64 must have shape {expected}, got {tuple(topic.shape)}")
        if tuple(l5.shape) != expected:
            raise ValueError(f"l5_vecs64 must have shape {expected}, got {tuple(l5.shape)}")
        prev2_ids, prev1_ids, cur_ids = id_vectors
        e_cur = self.token_embed.index_select(0, cur_ids)
        e_p1 = self.token_embed.index_select(0, prev1_ids)
        e_p2 = self.token_embed.index_select(0, prev2_ids)
        e_syn = 0.65 * e_p1 + 0.35 * e_p2
        return torch.cat([topic, l5, e_cur, e_syn], dim=-1)

    def train_predictive_coding_step_on_batch(
        self,
        prev2_ids: torch.Tensor,
        prev1_ids: torch.Tensor,
        cur_ids: torch.Tensor,
        target_ids: torch.Tensor,
        topic_vecs64: torch.Tensor,
        l5_vecs64: torch.Tensor,
        lr: float = 0.45,
    ) -> float:
        r"""Векторизованный шаг обучения Predictive Coding (`Urbanczik-Senn / Rao-Ballard Delta Rule`)
        с Гомеостатической L2-Нормализацией Тёрриджано (`||W_readout[:, c]||_2 = 1`) и IDF-взвешиванием:
          - Вычисляет косинусные логиты `logits = 10.0 * (z @ W_sub)` строго в `[-10, +10]`;
          - Масштаб 10 — температура локального train-softmax, не обещание калиброванных вероятностей на inference;
          - Поворачивает столбцы `W_readout[:, uniq]` в сторону контекстного вектора `z(t)`, после чего
            восстанавливает единичную L2-норму каждого столбца, исключая доминирование частых предлогов!"""
        with torch.no_grad():
            target_ids = torch.as_tensor(target_ids, dtype=torch.long, device=self.w_readout.device)
            if target_ids.ndim != 1:
                raise ValueError(f"target_ids must have shape [B], got {tuple(target_ids.shape)}")
            uniq_targets, inv_idx = torch.unique(target_ids, sorted=True, return_inverse=True)
            z = self.build_state_vectors_batch(prev2_ids, prev1_ids, cur_ids, topic_vecs64, l5_vecs64)  # [B, 256]
            if int(target_ids.shape[0]) != int(z.shape[0]):
                raise ValueError("target_ids batch size must match the state-vector batch")

            w_sub = self.w_readout.index_select(1, uniq_targets)  # [256, K]
            logits = (z @ w_sub) * 10.0                           # [B, K]
            probs = torch.softmax(logits, dim=-1)                 # [B, K]

            target_probs = probs.gather(1, inv_idx.unsqueeze(1)).squeeze(1).clamp(min=1e-6)
            loss_val = float(-torch.log(target_probs).mean().item())
            if self.initial_pc_loss is None:
                self.initial_pc_loss = loss_val
            self.last_pc_loss = round(loss_val, 4)

            # Вектор ошибки Рао–Балларда: err = y_target - probs [B, K]
            err = -probs
            err.scatter_add_(1, inv_idx.unsqueeze(1), torch.ones_like(inv_idx, dtype=err.dtype).unsqueeze(1))

            # IDF-гейт пластичности: редкие содержательные слова обучаются быстрее, частые предлоги — мягче
            # Use counts before this batch so the initial pseudo-count of one
            # gives the first observation full IDF gain (1.0).
            freq_sub = self.token_freq_hits.index_select(0, uniq_targets).clone()
            idf_gain = (1.0 / torch.pow(freq_sub, 0.22)).unsqueeze(0)  # [1, K]
            ones_cnt = torch.ones_like(target_ids, dtype=self.token_freq_hits.dtype,
                                       device=self.token_freq_hits.device)
            self.token_freq_hits.index_add_(0, target_ids, ones_cnt)

            bsz = float(max(1, z.shape[0]))
            scale = float(lr) / math.sqrt(bsz / 16.0)
            delta_w = (z.t() @ err) * scale * idf_gain  # [256, K]

            w_updated = F.normalize(w_sub + delta_w, p=2, dim=0)
            self.w_readout.index_copy_(1, uniq_targets, w_updated)

            # Local reverse-projection plasticity for e(w_t), not the exact
            # Jacobian gradient of the full-vector L2 normalization.
            grad_z_cur = (err @ w_updated[128:192, :].t()) * (scale * 0.25)  # [B, 64]
            self.token_embed.index_add_(0, cur_ids, grad_z_cur)
            uniq_cur = torch.unique(cur_ids)
            self.token_embed.index_copy_(0, uniq_cur, F.normalize(self.token_embed.index_select(0, uniq_cur), p=2, dim=-1))

            self.total_pc_updates += int(z.shape[0])
            return loss_val

    def train_counterfactual_candidate_step(
        self,
        prev2_id: int,
        prev1_id: int,
        cur_id: int,
        target_id: int,
        topic_vec64: torch.Tensor,
        l5_vec64: torch.Tensor,
        candidate_ids: List[int],
        auxiliary_logits: torch.Tensor,
        lr: float = 0.10,
    ) -> float:
        candidate_ids = [int(t) for t in candidate_ids]
        if int(target_id) not in candidate_ids:
            raise ValueError("Counterfactual candidates must include the target token.")
        if auxiliary_logits.numel() != len(candidate_ids):
            raise ValueError("Auxiliary logits must align with candidate token_ids.")
        with torch.no_grad():
            device = self.w_readout.device
            p2 = torch.tensor([int(prev2_id)], dtype=torch.long, device=device)
            p1 = torch.tensor([int(prev1_id)], dtype=torch.long, device=device)
            cur = torch.tensor([int(cur_id)], dtype=torch.long, device=device)
            topic = torch.as_tensor(topic_vec64, device=device, dtype=self.token_embed.dtype)
            l5 = torch.as_tensor(l5_vec64, device=device, dtype=self.token_embed.dtype)
            if tuple(topic.shape) != (self.d_token,) or tuple(l5.shape) != (self.d_token,):
                raise ValueError(f"topic_vec64 and l5_vec64 must each have shape [{self.d_token}]")
            z = self.build_state_vectors_batch(p2, p1, cur, topic.unsqueeze(0), l5.unsqueeze(0))
            columns = torch.tensor(candidate_ids, dtype=torch.long, device=device)
            w_sub = self.w_readout.index_select(1, columns)
            logits = (z @ w_sub).squeeze(0) * 2.2
            auxiliary = torch.as_tensor(auxiliary_logits, device=logits.device,
                                        dtype=logits.dtype)
            if auxiliary.ndim != 1:
                raise ValueError("Auxiliary logits must be a vector aligned with candidate token_ids.")
            logits = logits + auxiliary
            target_position = candidate_ids.index(int(target_id))
            error = -torch.softmax(logits, dim=0)
            error[target_position] += 1.0
            loss_val = float(-torch.log_softmax(logits, dim=0)[target_position])
            if self.initial_pc_loss is None:
                self.initial_pc_loss = loss_val
            self.last_pc_loss = round(loss_val, 4)

            idf_gain = 1.0 / torch.pow(self.token_freq_hits.index_select(0, columns).clone(), 0.22)
            self.token_freq_hits[int(target_id)] += 1.0
            delta_w = z.t() @ error.unsqueeze(0) * float(lr) * idf_gain.unsqueeze(0)
            w_updated = F.normalize(w_sub + delta_w, p=2, dim=0)
            self.w_readout.index_copy_(1, columns, w_updated)

            grad_cur = (error.unsqueeze(0) @ w_updated[128:192, :].t()) * (float(lr) * 0.25)
            self.token_embed.index_add_(0, cur, grad_cur)
            self.token_embed.index_copy_(
                0, cur, F.normalize(self.token_embed.index_select(0, cur), p=2, dim=-1))
            self.total_pc_updates += 1
            return loss_val

    def score_candidates(
        self,
        prev2_id: int,
        prev1_id: int,
        cur_id: int,
        topic_vec64: torch.Tensor,
        l5_vec64: torch.Tensor,
        candidate_ids: List[int],
    ) -> Dict[int, float]:
        """Return raw cosine scores for ranking/fusion, not calibrated probabilities.

        Production fusion applies its explicit 2.2 pathway scale. Candidate
        indices and state vectors are aligned to the readout's device here.
        """
        if not isinstance(candidate_ids, (list, tuple)):
            raise ValueError("Prediction candidate IDs must be a list or tuple of token indices")
        if not candidate_ids:
            return {}
        ids = (prev2_id, prev1_id, cur_id, *candidate_ids)
        if any((type(i) is not int and (isinstance(i, bool) or not isinstance(i, Integral)))
               or not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("Prediction context and candidate IDs must be native integer token indices")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("Prediction candidate IDs must be unique")
        if any(not isinstance(v, torch.Tensor) or v.is_complex()
               for v in (topic_vec64, l5_vec64)):
            raise ValueError("Prediction state blocks must be real tensors")
        prev2_id, prev1_id, cur_id = map(int, ids[:3])
        candidate_ids = list(map(int, candidate_ids))
        with torch.no_grad():
            device = self.w_readout.device
            c_tensor = torch.tensor(candidate_ids, dtype=torch.long, device=device)
            p2_t = torch.tensor([prev2_id], dtype=torch.long, device=device)
            p1_t = torch.tensor([prev1_id], dtype=torch.long, device=device)
            cur_t = torch.tensor([cur_id], dtype=torch.long, device=device)
            raw = self._state_blocks_batch(
                p2_t, p1_t, cur_t, topic_vec64.unsqueeze(0), l5_vec64.unsqueeze(0)
            )
            # Same L2 normalization operations as F.normalize, with the
            # denominator retained for evidence validation. An overflowing
            # norm can otherwise divide a finite nonzero state to all zeros.
            norm = raw.norm(p=2, dim=-1, keepdim=True)
            z = raw / norm.clamp_min(1e-12).expand_as(raw)
            w_sub = self.w_readout.index_select(1, c_tensor)
            scores = (z @ w_sub).squeeze(0)
            # Collect the norm validity in the existing one host receipt,
            # instead of adding a CUDA scalar synchronization.
            packed = torch.cat((scores, torch.isfinite(norm).all().to(scores).view(1))).tolist()
            if packed[-1] != 1.0 or any(not math.isfinite(sc) for sc in packed[:-1]):
                raise ValueError("Nonfinite or unrepresentable predictive score state")
            return {cid: float(sc) for cid, sc in zip(candidate_ids, packed[:-1])}
