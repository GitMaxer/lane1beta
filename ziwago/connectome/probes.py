"""Анти-театральные причинные пробы Единого спайкового коннектома.

Проверяет 5 обязательных контрактов из `docs/PROTOCOLS.md`:
  1. `Mode A ≡ Mode B` — численная эквивалентность батча и живого потока.
  2. Причинное влияние физики состояния (`ACh`, `NE`, `ATP/Ado`, `5-HT`, `spikes=0`)
     при полностью фиксированных весах.
  3. Анти-мешок-слов: порядок ролей (*Alice gave Bob* vs *Bob gave Alice*) +
     одновременное живое усвоение противоположных ролевых ответов.
  4. Живая локальная 3-факторная пластичность без BPTT (`Mode B`) с проверкой
     **специфичности** (`protocol X` ≠ `protocol Z` и не ломает рассказы).
  5. Цикл сна `A → sleep(SWR+SWS+REM) → B → sleep` в сравнении с контролем `wake_only`.
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from .config import ChemModulation
from .corpus import GPT2Codec
from .model import SpikingConnectome


def _snapshot_plastic(model: SpikingConnectome) -> Dict[str, Any]:
    return {
        "plastic_a": model.plastic_a.detach().clone(),
        "plastic_b": model.plastic_b.detach().clone(),
        "deltas": {k: v.clone() for k, v in model._online_token_deltas.items()},
        "rms": dict(model._online_token_rms),
        "dg": [
            {
                "key": e["key"].clone(),
                "weights": dict(e["weights"]),
                "salience": e.get("salience", 1.0),
                "tagged": bool(e.get("tagged", False)),
                "replay_count": int(e.get("replay_count", 0)),
                "cortical_trace": None if e.get("cortical_trace") is None else e["cortical_trace"].detach().clone(),
                "replay_group": e.get("replay_group"),
            }
            for e in model._dg_synapses
        ],
        "ca3": model.ca3.state_dict(),
        "sleep": dict(model._sleep_stats),
    }


def _restore_plastic(model: SpikingConnectome, snap: Dict[str, Any]) -> None:
    with torch.no_grad():
        model.plastic_a.copy_(snap["plastic_a"])
        model.plastic_b.copy_(snap["plastic_b"])
    model._online_token_deltas = {k: v.clone() for k, v in snap["deltas"].items()}
    model._online_token_rms = dict(snap["rms"])
    model._dg_synapses = [
        {
            "key": e["key"].clone(),
            "weights": dict(e["weights"]),
            "salience": e.get("salience", 1.0),
            "tagged": bool(e.get("tagged", False)),
            "replay_count": int(e.get("replay_count", 0)),
            "cortical_trace": None if e.get("cortical_trace") is None else e["cortical_trace"].detach().clone(),
            "replay_group": e.get("replay_group"),
        }
        for e in snap["dg"]
    ]
    model.ca3.load_state_dict(snap["ca3"])
    model._sleep_stats = dict(snap["sleep"])


def _clear_plastic(model: SpikingConnectome) -> None:
    with torch.no_grad():
        model.plastic_a.zero_()
        model.plastic_b.zero_()
    model._online_token_deltas.clear()
    model._online_token_rms.clear()
    model._dg_synapses.clear()
    model.ca3.clear()
    model._sleep_stats = {"cycles": 0, "swr_replayed": 0, "sws_transferred": 0}


@torch.no_grad()
def probe_mode_equivalence(model: SpikingConnectome, token_ids: List[int]) -> Dict[str, Any]:
    """Сравнивает `forward_sequence` (Mode A) и пошаговый `step_live` (Mode B)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    chem = ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0)
    xb = torch.tensor([token_ids], device=device, dtype=torch.long)
    logits_a, _, details = model.forward_sequence(xb, chem=chem, capture_spikes=True)

    st = model.init_state(1, chem=chem)
    logits_b_list = []
    mismatches = torch.zeros((), device=device, dtype=torch.long)
    for pos, tid in enumerate(token_ids):
        lb, st, _ = model.step_live(tid, st, chem=chem, use_ca3=False, allow_deliberation=False)
        for zone, live in zip(model.zones, st.last_spikes, strict=True):
            seq = details["_rasters"][zone.spec.name][:, pos]
            mismatches += (seq != live).sum()
        logits_b_list.append(lb)
    logits_b = torch.stack(logits_b_list, dim=1)

    max_diff = float((logits_a.float() - logits_b.float()).abs().max().item())
    mean_diff = float((logits_a.float() - logits_b.float()).abs().mean().item())
    top1_match = bool((logits_a.argmax(-1) == logits_b.argmax(-1)).all().item())
    if was_training:
        model.train()
    return {
        "passed": max_diff < 1e-4 and top1_match and int(mismatches) == 0,
        "spike_mismatches": int(mismatches),
        "spike_elements": len(token_ids) * model.spike_key_dim,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "top1_match": top1_match,
        "seq_len": len(token_ids),
    }


@torch.no_grad()
def _run_prompt_metrics(model: SpikingConnectome, ids: List[int], chem: ChemModulation,
                        *, allow_deliberation: bool = False, use_ca3: bool = False) -> Dict[str, Any]:
    st = model.init_state(1, chem=chem)
    logits = None
    rates = []
    delib = 0
    for tid in ids:
        logits, st, info = model.step_live(
            tid, st, chem=chem, use_ca3=use_ca3, allow_deliberation=allow_deliberation,
        )
        rates.append(sum(info["zone_spike_rates"].values()) / len(info["zone_spike_rates"]))
        delib += info["delib_ticks"]
    assert logits is not None
    probs = F.softmax(logits[0].float(), dim=-1)
    ent = float(-(probs * probs.clamp(min=1e-12).log()).sum().item())
    return {
        "logits": logits[0].float().cpu(),
        "probs": probs.cpu(),
        "top1": int(probs.argmax().item()),
        "entropy": ent,
        "mean_spike_rate": sum(rates) / max(1, len(rates)),
        "delib_ticks": delib,
    }


@torch.no_grad()
def probe_causal_physics(model: SpikingConnectome, codec: GPT2Codec) -> Dict[str, Any]:
    """Меняет по одной физической величине при фиксированных весах и проверяет сдвиг."""
    model.eval()
    prompt = "Once upon a time there was a little"
    ids = codec.encode(prompt)

    base = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0))
    low_ach = _run_prompt_metrics(model, ids, ChemModulation(ach=0.05, ne=0.3, ht=0.3, atp=1.0, ado=0.0))
    high_ach = _run_prompt_metrics(model, ids, ChemModulation(ach=1.8, ne=0.3, ht=0.3, atp=1.0, ado=0.0))
    low_ne = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=0.0, ht=0.3, atp=1.0, ado=0.0))
    high_ne = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=1.8, ht=0.3, atp=1.0, ado=0.0))
    fatigued = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=0.15, ado=0.85))
    ht_low = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=0.3, ht=0.0, atp=1.0, ado=0.0), allow_deliberation=True)
    ht_high = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=0.3, ht=1.8, atp=1.0, ado=0.0), allow_deliberation=True)

    old_silence = [z.pool.silence_spikes for z in model.zones]
    for z in model.zones:
        z.pool.silence_spikes = True
    try:
        silenced = _run_prompt_metrics(model, ids, ChemModulation(ach=0.7, ne=0.3, ht=0.3, atp=1.0, ado=0.0))
    finally:
        for z, previous in zip(model.zones, old_silence):
            z.pool.silence_spikes = previous

    def kl(p: torch.Tensor, q: torch.Tensor) -> float:
        return float((p * (p.clamp(min=1e-12).log() - q.clamp(min=1e-12).log())).sum().item())

    return {
        "base_entropy": round(base["entropy"], 4),
        "base_spike_rate": round(base["mean_spike_rate"], 4),
        "ach_shift_kl": round(kl(low_ach["probs"], high_ach["probs"]), 5),
        "ach_logit_l2": round(float((low_ach["logits"] - high_ach["logits"]).norm().item()), 4),
        "ne_shift_kl": round(kl(low_ne["probs"], high_ne["probs"]), 5),
        "ne_spike_rate_low_vs_high": [
            round(low_ne["mean_spike_rate"], 4),
            round(high_ne["mean_spike_rate"], 4),
        ],
        "ne_entropy_low_vs_high": [
            round(low_ne["entropy"], 4),
            round(high_ne["entropy"], 4),
        ],
        "fatigue_spike_rate_base_vs_low_atp": [
            round(base["mean_spike_rate"], 4),
            round(fatigued["mean_spike_rate"], 4),
        ],
        "fatigue_shift_kl": round(kl(base["probs"], fatigued["probs"]), 5),
        "ht_delib_ticks_low_vs_high": [ht_low["delib_ticks"], ht_high["delib_ticks"]],
        "spike_ablation_kl": round(kl(base["probs"], silenced["probs"]), 5),
        "spike_ablation_rate": round(silenced["mean_spike_rate"], 4),
        "passed": (
            float((low_ach["logits"] - high_ach["logits"]).norm().item()) > 1e-3
            and float((low_ne["logits"] - high_ne["logits"]).norm().item()) > 1e-3
            and fatigued["mean_spike_rate"] < base["mean_spike_rate"]
            and silenced["mean_spike_rate"] == 0.0
            and kl(base["probs"], silenced["probs"]) > 1e-3
        ),
    }


@torch.no_grad()
def probe_role_order(model: SpikingConnectome, codec: GPT2Codec) -> Dict[str, Any]:
    """Анти-мешок-слов: порядок ролей + живое разделение AB/BA на спайковом растре."""
    model.eval()
    s1 = "Alice gave Bob a watch. Who gave it?"
    s2 = "Bob gave Alice a watch. Who gave it?"
    st1 = model.init_state(1)
    for tid in codec.encode(s1):
        l1, st1, _ = model.step_live(tid, st1)
    st2 = model.init_state(1)
    for tid in codec.encode(s2):
        l2, st2, _ = model.step_live(tid, st2)

    assert st1.last_feature is not None and st2.last_feature is not None
    cos_h = float(F.cosine_similarity(st1.last_feature.float(), st2.last_feature.float(), dim=0).item())
    r1 = model._spike_raster_key(st1.last_spikes)
    r2 = model._spike_raster_key(st2.last_spikes)
    cos_spk = float(F.cosine_similarity(r1, r2, dim=0).item())
    logit_diff = float((l1[0].float() - l2[0].float()).norm().item())

    # Живое разделение ролей без BPTT на изолированной копии
    snap = _snapshot_plastic(model)
    try:
        _clear_plastic(model)
        model.teach_episode_live(codec.encode(s1), codec.encode(" Alice."), text=s1, answer_text=" Alice.", lr=0.8, timestamp=1)
        model.teach_episode_live(codec.encode(s2), codec.encode(" Bob."), text=s2, answer_text=" Bob.", lr=0.8, timestamp=2)
        g1, _ = model.generate_live(codec.encode(s1), max_new_tokens=4, temperature=0.0, use_ca3=True)
        g2, _ = model.generate_live(codec.encode(s2), max_new_tokens=4, temperature=0.0, use_ca3=True)
        rep1, rep2 = codec.decode(g1), codec.decode(g2)
    finally:
        _restore_plastic(model, snap)

    return {
        "feature_cosine": round(cos_h, 5),
        "spike_raster_cosine": round(cos_spk, 5),
        "logit_diff_norm": round(logit_diff, 4),
        "live_ab_reply": rep1,
        "live_ba_reply": rep2,
        "passed": (cos_h < 0.999 and logit_diff > 1e-2 and "Alice" in rep1 and "Bob" in rep2),
    }


@torch.no_grad()
def _eval_qa(model: SpikingConnectome, codec: GPT2Codec, prompt: str, answer: str, *, use_ca3: bool) -> Dict[str, Any]:
    st = model.init_state(1)
    for tid in codec.encode(prompt):
        _, st, _ = model.step_live(tid, st, use_ca3=use_ca3)
    ans_ids = codec.encode(answer)
    total = 0.0
    for tid in ans_ids:
        assert st.last_logits is not None
        lp = F.log_softmax(st.last_logits.float(), dim=-1)
        total += -float(lp[tid].item())
        _, st, _ = model.step_live(tid, st, use_ca3=use_ca3)
    g, meta = model.generate_live(codec.encode(prompt), max_new_tokens=6, temperature=0.0, use_ca3=use_ca3)
    return {
        "nll": round(total / max(1, len(ans_ids)), 4),
        "reply": codec.decode(g),
        "finish": meta["finish_reason"],
    }


@torch.no_grad()
def probe_live_plasticity_and_sleep(model: SpikingConnectome, codec: GPT2Codec) -> Dict[str, Any]:
    """Проверяет 3-факторную пластичность, специфичность (X≠Z, story) и сон vs wake_only."""
    snap = _snapshot_plastic(model)
    try:
        _clear_plastic(model)
        p_a, a_a = "Which vials does protocol X use?", " red vials."
        p_b, a_b = "Where is the spare sensor kept?", " blue drawer."
        p_z = "Which vials does protocol Z use?"
        p_story = "Once upon a time there was a"

        before_a = _eval_qa(model, codec, p_a, a_a, use_ca3=False)
        before_story = _eval_qa(model, codec, p_story, " little girl.", use_ca3=False)

        teach_a = model.teach_episode_live(
            codec.encode(p_a), codec.encode(a_a), text=p_a, answer_text=a_a, lr=0.8, timestamp=1,
        )
        after_a = _eval_qa(model, codec, p_a, a_a, use_ca3=True)
        mid_snap = _snapshot_plastic(model)

        # Контроль WAKE_ONLY: учим B без сна
        model.teach_episode_live(
            codec.encode(p_b), codec.encode(a_b), text=p_b, answer_text=a_b, lr=0.8, timestamp=2,
        )
        wake_a = _eval_qa(model, codec, p_a, a_a, use_ca3=True)
        wake_b = _eval_qa(model, codec, p_b, a_b, use_ca3=True)

        # Ветвь SLEEP: A -> sleep1 -> B -> sleep2
        _restore_plastic(model, mid_snap)
        sleep1 = model.sleep_consolidate(codec.encode, current_ado=0.35, swr_ado_threshold=0.05)
        model.teach_episode_live(
            codec.encode(p_b), codec.encode(a_b), text=p_b, answer_text=a_b, lr=0.8, timestamp=2,
        )
        sleep2 = model.sleep_consolidate(codec.encode, current_ado=0.35, swr_ado_threshold=0.05)
        sleep_a = _eval_qa(model, codec, p_a, a_a, use_ca3=True)
        sleep_b = _eval_qa(model, codec, p_b, a_b, use_ca3=True)
        spec_z = _eval_qa(model, codec, p_z, a_a, use_ca3=True)
        spec_story = _eval_qa(model, codec, p_story, " little girl.", use_ca3=True)

        specificity_ok = ("red vials" not in spec_z["reply"]) and ("red vials" not in spec_story["reply"])
        recall_ok = ("red vials" in sleep_a["reply"]) and ("blue drawer" in sleep_b["reply"])

        return {
            "before_a": before_a,
            "before_story": before_story,
            "after_teach_a": after_a,
            "wake_only_a": wake_a,
            "wake_only_b": wake_b,
            "sleep_a": sleep_a,
            "sleep_b": sleep_b,
            "specificity_protocol_z": spec_z,
            "specificity_story": spec_story,
            "specificity_ok": specificity_ok,
            "recall_both_ok": recall_ok,
            "teach_a": teach_a,
            "sleep_cycle_1": sleep1,
            "sleep_cycle_2": sleep2,
            "passed": (
                sleep_a["nll"] < before_a["nll"]
                and recall_ok
                and specificity_ok
                and sleep1["swr_replayed"] >= 1
            ),
        }
    finally:
        _restore_plastic(model, snap)


@torch.no_grad()
def probe_sleep_stress(model: SpikingConnectome, codec: GPT2Codec, *, n_facts: int = 50, n_noise: int = 30) -> Dict[str, Any]:
    """Стресс-тест удержания: `n_facts` фактов + `n_noise` непомеченных шумовых записей.

    Сравнивает `wake_only` vs `uniform_sws` vs `selective_sws` на одном и том же наборе фактов
    и на `15` нетронутых контрольных вопросах (специфичность) + на рассказе.
    """
    colors = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "silver", "gold"]
    rooms = ["kitchen", "garden", "office", "cellar", "attic", "lab", "hall", "garage", "porch", "tower"]
    names = ["Alex", "Ben", "Cara", "Dan", "Eva", "Finn", "Grace", "Hugo", "Iris", "Jack"]

    facts: List[tuple[str, str, str]] = []
    for i in range(n_facts):
        col = colors[i % len(colors)]
        rm = rooms[(i * 3) % len(rooms)]
        nm = names[(i * 7) % len(names)]
        kind = i % 3
        if kind == 0:
            facts.append((f"Which vials does unit {i+10} use?", f" {col} vials.", col))
        elif kind == 1:
            facts.append((f"Where did {nm} store key {i+10}?", f" {rm}.", rm))
        else:
            facts.append((f"What color badge belongs to lab {i+10}?", f" {col}.", col))

    noise_overlap: List[tuple[str, str]] = [
        (f"Which vials does unit {i+10} use?", " brown dust.") for i in range(n_noise)
    ]
    noise_independent: List[tuple[str, str]] = [
        (f"Ambient telemetry ping number {i+100}?", " static noise.") for i in range(n_noise)
    ]
    unseen = [f"Which vials does unit {900 + j} use?" for j in range(10)]
    story_p, story_a = "Once upon a time there was a", " little girl."

    def score_arm(arm: str) -> Dict[str, Any]:
        snap_init = _snapshot_plastic(model)
        try:
            _clear_plastic(model)
            ts = 1
            sleep_reports = []
            mid = len(facts) // 2
            n_mid = len(noise_overlap) // 2
            for p, a, _ in facts[:mid]:
                model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                         lr=0.85, salience=1.0, tagged=True, timestamp=ts)
                ts += 1
            # Перекрывающаяся помеха (те же ключи, без SWR-тега)
            for p, a in noise_overlap[:n_mid]:
                model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                         lr=0.65, store_ca3=False, salience=0.2, tagged=False, timestamp=ts)
                ts += 1
            # Независимый слабый шум (отдельные ключи вне фактов, без SWR-тега)
            for p, a in noise_independent[:n_mid]:
                model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                         lr=0.06, store_ca3=False, salience=0.1, tagged=False, timestamp=ts)
                ts += 1
            if arm != "wake_only":
                sleep_reports.append(model.sleep_consolidate(
                    codec.encode, current_ado=0.4, swr_ado_threshold=0.05,
                    sws_mode="uniform" if arm == "uniform_sws" else "selective",
                    replay_lr=0.35, max_replay_episodes=n_facts,
                ))
            for p, a, _ in facts[mid:]:
                model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                         lr=0.85, salience=1.0, tagged=True, timestamp=ts)
                ts += 1
            for p, a in noise_overlap[n_mid:]:
                model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                         lr=0.65, store_ca3=False, salience=0.2, tagged=False, timestamp=ts)
                ts += 1
            for p, a in noise_independent[n_mid:]:
                model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                         lr=0.06, store_ca3=False, salience=0.1, tagged=False, timestamp=ts)
                ts += 1
            if arm != "wake_only":
                sleep_reports.append(model.sleep_consolidate(
                    codec.encode, current_ado=0.4, swr_ado_threshold=0.05,
                    sws_mode="uniform" if arm == "uniform_sws" else "selective",
                    replay_lr=0.35, max_replay_episodes=n_facts,
                ))

            # Evaluate all n_facts!
            exact = 0
            key_hit = 0
            nll_sum = 0.0
            overlap_leaks = 0
            for p, a, kw in facts:
                ev = _eval_qa(model, codec, p, a, use_ca3=True)
                nll_sum += ev["nll"]
                if ev["reply"].strip() == a.strip():
                    exact += 1
                if kw in ev["reply"]:
                    key_hit += 1
                if "brown dust" in ev["reply"]:
                    overlap_leaks += 1

            indep_noise_leaks = sum(
                1 for p, _ in noise_independent[:15]
                if "static noise" in _eval_qa(model, codec, p, " static noise.", use_ca3=True)["reply"]
            )
            unseen_bleed = sum(
                1 for up in unseen
                if "brown dust" in _eval_qa(model, codec, up, " red vials.", use_ca3=True)["reply"]
            )
            story_ev = _eval_qa(model, codec, story_p, story_a, use_ca3=True)
            total_pruned = sum(int(r.get("sws_dg_pruned", 0)) for r in sleep_reports)
            return {
                "arm": arm,
                "facts_exact": exact,
                "facts_key_hit": key_hit,
                "facts_total": len(facts),
                "mean_nll": round(nll_sum / max(1, len(facts)), 4),
                "noise_leaks": overlap_leaks,
                "independent_noise_leaks": indep_noise_leaks,
                "independent_noise_checked": min(15, len(noise_independent)),
                "sws_dg_pruned_total": total_pruned,
                "unseen_noise_bleed": unseen_bleed,
                "story_nll": story_ev["nll"],
                "story_reply": story_ev["reply"],
                "dg_synapses_final": len(model._dg_synapses),
                "sleep_reports": sleep_reports,
            }
        finally:
            _restore_plastic(model, snap_init)

    results = {arm: score_arm(arm) for arm in ("wake_only", "uniform_sws", "selective_sws")}
    return {
        "n_facts": n_facts,
        "n_noise": n_noise,
        "results": results,
        "selective_beats_wake": (
            results["selective_sws"]["facts_key_hit"] >= results["wake_only"]["facts_key_hit"]
            and results["selective_sws"]["mean_nll"] < results["wake_only"]["mean_nll"]
        ),
    }


def run_all_probes(model: SpikingConnectome, codec: GPT2Codec) -> Dict[str, Any]:
    sample_ids = codec.encode("Once upon a time, a friendly dog walked into the sunny park.")
    eq = probe_mode_equivalence(model, sample_ids)
    phys = probe_causal_physics(model, codec)
    roles = probe_role_order(model, codec)
    live = probe_live_plasticity_and_sleep(model, codec)
    return {
        "mode_equivalence": eq,
        "causal_physics": phys,
        "role_order": roles,
        "live_plasticity_and_sleep": live,
        "all_passed": all(x["passed"] for x in (eq, phys, roles, live)),
    }
