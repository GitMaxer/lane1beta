"""Sparse cortical bank selection and training delegation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class ReadoutBanks:
    """Selects the active token domain and delegates sparse bank learning."""

    @staticmethod
    def _imprint_ca3_pole(
        readout,
        query: torch.Tensor,
        stimulus_ids: List[int],
        response_content_ids: List[int],
        f_mod: float,
    ) -> int:
        """Create/merge one CA3 cue pole and return its stable row index."""
        s_sdr_a = readout._compute_cortical_sdr2048(stimulus_ids, normalize=False)
        s_sdr_b = readout._compute_cortical_sdr2048(
            response_content_ids, normalize=False)
        bi_sdr = torch.clamp(s_sdr_a + 0.95 * s_sdr_b, max=1.2)
        readout.sdr_column_usage.add_((bi_sdr > 0).float() * 0.25)

        n_poles = int(readout.w_ca3_attractors.shape[0])
        if n_poles == 0:
            readout.w_ca3_attractors = query.unsqueeze(0).clone()
            readout.w_ca3_sdr = bi_sdr.unsqueeze(0).clone()
            readout.w_ca3_salience = torch.tensor([float(f_mod)], dtype=torch.float32)
            return 0

        similarities = readout.w_ca3_attractors @ query
        max_sim, max_idx = torch.max(similarities, dim=0)
        pole_idx = int(max_idx.item())
        if float(max_sim.item()) >= 0.985:
            readout.w_ca3_sdr[pole_idx] = torch.max(readout.w_ca3_sdr[pole_idx], bi_sdr)
            readout.w_ca3_salience[pole_idx] = max(
                float(readout.w_ca3_salience[pole_idx].item()), float(f_mod))
        elif n_poles < 4096:
            pole_idx = n_poles
            readout.w_ca3_attractors = torch.cat(
                [readout.w_ca3_attractors, query.unsqueeze(0)], dim=0)
            readout.w_ca3_sdr = torch.cat([readout.w_ca3_sdr, bi_sdr.unsqueeze(0)], dim=0)
            readout.w_ca3_salience = torch.cat(
                [readout.w_ca3_salience,
                 torch.tensor([float(f_mod)], dtype=torch.float32)], dim=0)
        else:
            readout.w_ca3_attractors[pole_idx] = F.normalize(
                0.92 * readout.w_ca3_attractors[pole_idx] + 0.08 * query, p=2, dim=0)
            readout.w_ca3_sdr[pole_idx] = torch.clamp(
                0.90 * readout.w_ca3_sdr[pole_idx] + 0.25 * bi_sdr, max=1.2)
            readout.w_ca3_salience[pole_idx] = max(
                float(readout.w_ca3_salience[pole_idx].item()), float(f_mod))
        return pole_idx

    @staticmethod
    def learn_bank(
        readout,
        q_vec: torch.Tensor,
        d_nmda: torch.Tensor,
        target_col: int,
        auxiliary_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        if not readout.learning_enabled:
            return {"accepted": False, "reason": "learning_disabled"}
        n_active = len(readout.col_to_tok)
        components = readout._readout_components(d_nmda, q_vec, n_active)
        base_logits = readout.logit_scale * (
            components["dendritic"] + components["core"] + components["swr"])
        if auxiliary_logits is not None:
            base_logits = base_logits + auxiliary_logits.to(base_logits)
        logits = base_logits + readout.logit_scale * components["bank"]
        budget = min(n_active, readout.bank_router.max_token_ids)
        cols = torch.topk(logits, k=budget).indices.tolist()
        if target_col not in cols:
            cols[-1] = target_col
        tokens = [readout.col_to_tok[c] for c in cols]
        return readout.bank_router.learn_sparse(
            q_vec,
            d_nmda,
            readout.col_to_tok[target_col],
            tokens,
            learning_rate=0.1,
            all_token_ids=readout.col_to_tok,
            base_logits=base_logits,
            residual_gain=readout.logit_scale * readout.router_residual_bound,
        )

    @staticmethod
    def imprint_response_sequence(
        readout,
        q_vec: torch.Tensor,
        response_vecs: List[torch.Tensor],
        response_ids: List[int],
        f_mod: float = 1.5,
        stimulus_ids: Optional[List[int]] = None,
        response_content_ids: Optional[List[int]] = None,
    ) -> None:
        if not readout.learning_enabled or len(response_ids) < 2:
            return
        if not math.isfinite(f_mod):
            raise ValueError("Readout modulation must be finite.")
        with torch.no_grad():
            q_norm = F.normalize(q_vec, p=2, dim=0)
            pole_idx: Optional[int] = None
            if stimulus_ids is not None or readout.w_ca3_attractors.shape[0] == 0:
                pole_idx = ReadoutBanks._imprint_ca3_pole(
                    readout, q_norm,
                    stimulus_ids if stimulus_ids is not None else response_ids,
                    response_content_ids if response_content_ids is not None else response_ids,
                    f_mod)
            else:
                pole_idx, _ = readout.resolve_episode_pole(q_norm)

            for tid in response_ids:
                readout._ensure_token_col(tid)
            if pole_idx is not None:
                readout.register_episode_trace(pole_idx, response_ids)
            d_list: List[torch.Tensor] = []
            col_targets: List[int] = []
            for pos in range(len(response_ids)):
                col_targets.append(readout.tok_to_col[int(response_ids[pos])])
                (vp2, vp1, vc), h_prev, s_em = readout.basal_prefix_state(
                    q_norm, response_vecs[:pos])
                d_list.append(readout.compute_dendritic_plateau_state(
                    vp2, vp1, vc, pos, q_norm, h_prev=h_prev, s_emitted=s_em))
            for d_nmda, target_col in zip(d_list, col_targets):
                readout._learn_readout_token(d_nmda, q_norm, target_col, f_mod)
            readout._w_eff_cache = None

    @staticmethod
    def imprint_response_batch_vectorized(
        readout,
        batch_items: List[Tuple[torch.Tensor, List[torch.Tensor], List[int], float, List[int], List[int]]],
        auxiliary_logits: Optional[List[List[torch.Tensor]]] = None,
        memory_query_vecs: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, object]:
        credit_stats = {
            "readout_token_updates": 0, "protected_core_token_updates": 0,
            "readout_step_limited": 0, "readout_max_effective_gain": 0.0,
            "readout_step_factor_sum": 0.0, "readout_step_factor_max": 0.0,
            "bank_token_updates": 0, "bank_token_rejections": 0,
            "bank_backtracking_steps": 0, "bank_limited_mask_updates": 0,
            "bank_update_tokens_requested": 0, "bank_update_tokens_selected": 0,
            "bank_gradient_entries_selected": 0, "bank_memory_budget_rejections": 0,
            "bank_capacity_rejections": 0, "bank_objective_rejections": 0,
            "bank_no_signal_rejections": 0, "bank_other_rejections": 0,
            "bank_pruned_entries": 0,
            "fisher_entries_selected": 0, "fisher_entries_added": 0,
            "fisher_entries_evicted": 0, "fisher_proximal_applied": False,
            "fisher_proximal_max_displacement": 0.0,
            "mca_entries_selected": 0, "mca_entries_added": 0,
            "mca_entries_evicted": 0, "mca_min_row_susceptibility": 1.0,
            "acl_min_gate": 1.0, "acl_mean_gate": 1.0,
            "dcc_min_plasticity": 1.0, "dcc_mean_plasticity": 1.0,
            "fisher_enabled": False, "mca_enabled": False,
            "acl_enabled": False, "dcc_enabled": False,
            "fisher_created": False, "mca_created": False,
            "acl_created": False, "dcc_created": False,
            "dcc_g_inh_connected": False, "dcc_sigma_noise_connected": False,
            "episode_trace_registrations": 0, "episode_trace_conflicts": 0,
            "pair_training_stats": [],
        }
        credit_stats["pair_training_stats"] = [
            {"item_index": index, "target_positions": 0,
             "readout_token_updates": 0, "bank_token_updates": 0}
            for index in range(len(batch_items))
        ]
        if not readout.learning_enabled or not batch_items:
            return credit_stats
        if any(not math.isfinite(item[3]) for item in batch_items):
            raise ValueError("Readout modulation must be finite.")
        if auxiliary_logits is not None and len(auxiliary_logits) != len(batch_items):
            raise ValueError("Auxiliary batches must align with response batches.")
        if memory_query_vecs is not None and len(memory_query_vecs) != len(batch_items):
            raise ValueError("Memory queries must align with response batches.")
        with torch.no_grad():
            for _, _, response_ids, _, _, _ in batch_items:
                for tid in response_ids:
                    readout._ensure_token_col(tid)
            d_all: List[torch.Tensor] = []
            t_all: List[int] = []
            f_all: List[float] = []
            q_all: List[torch.Tensor] = []
            aux_all: List[Optional[torch.Tensor]] = []
            item_all: List[int] = []
            for item_idx, (q_vec, response_vecs, response_ids, f_mod,
                           s_content, r_content) in enumerate(batch_items):
                item_aux = auxiliary_logits[item_idx] if auxiliary_logits is not None else None
                if item_aux is not None and len(item_aux) != len(response_ids):
                    raise ValueError("Auxiliary logits must align with response positions.")
                if len(response_ids) < 2:
                    continue
                q_norm = F.normalize(q_vec, p=2, dim=0)
                memory_q = (q_norm if memory_query_vecs is None else
                            F.normalize(memory_query_vecs[item_idx], dim=0))
                pole_idx = ReadoutBanks._imprint_ca3_pole(
                    readout, memory_q, s_content, r_content, f_mod)
                # The sequence trace is the address CA3 uses at inference to
                # recover the next element of this learned episode. Without it,
                # the SWR matrix could learn but the apical path had no trajectory.
                trace_status = readout.register_episode_trace(pole_idx, response_ids)
                credit_stats["episode_trace_registrations"] += int(trace_status == "unique")
                credit_stats["episode_trace_conflicts"] += int(trace_status == "ambiguous")
                credit_stats["pair_training_stats"][item_idx]["episode_trace_status"] = trace_status
                for tid in response_ids:
                    readout._ensure_token_col(tid)
                for pos in range(len(response_ids)):
                    t_all.append(readout.tok_to_col[int(response_ids[pos])])
                    f_all.append(float(f_mod))
                    q_all.append(q_norm)
                    item_all.append(item_idx)
                    (vp2, vp1, vc), h_prev, s_em = readout.basal_prefix_state(
                        q_norm, response_vecs[:pos])
                    d_all.append(readout.compute_dendritic_plateau_state(
                        vp2, vp1, vc, pos, q_norm, h_prev=h_prev, s_emitted=s_em))
                    aux_all.append(item_aux[pos] if item_aux is not None else None)
            if not d_all:
                return credit_stats
            mean_keys = {"acl_mean_gate", "dcc_mean_plasticity"}
            min_keys = {"mca_min_row_susceptibility", "acl_min_gate", "dcc_min_plasticity"}
            max_keys = {"readout_max_effective_gain", "readout_step_factor_max",
                        "fisher_proximal_max_displacement"}
            mean_sums = {key: 0.0 for key in mean_keys}
            stats_count = 0
            for d_nmda, target_col, f_mod, q_norm, aux, item_idx in zip(
                    d_all, t_all, f_all, q_all, aux_all, item_all):
                token_stats = readout._learn_readout_token(
                    d_nmda, q_norm, target_col, f_mod, aux)
                item_stats = credit_stats["pair_training_stats"][item_idx]
                item_stats["target_positions"] += 1
                item_stats["readout_token_updates"] += int(
                    token_stats.get("readout_token_updates", 0))
                item_stats["bank_token_updates"] += int(
                    token_stats.get("bank_token_updates", 0))
                stats_count += 1
                for key, value in token_stats.items():
                    if key in mean_keys:
                        mean_sums[key] += float(value)
                    elif isinstance(value, bool):
                        credit_stats[key] = bool(credit_stats.get(key, False) or value)
                    elif isinstance(value, (int, float)):
                        if key in min_keys:
                            credit_stats[key] = min(float(credit_stats.get(key, value)), float(value))
                        elif key in max_keys:
                            credit_stats[key] = max(float(credit_stats.get(key, value)), float(value))
                        else:
                            credit_stats[key] = credit_stats.get(key, 0) + value
                    else:
                        credit_stats[key] = value
            for key, total in mean_sums.items():
                credit_stats[key] = total / stats_count if stats_count else 1.0
            readout._w_eff_cache = None
        return credit_stats
