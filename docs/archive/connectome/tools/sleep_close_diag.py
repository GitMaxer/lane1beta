"""Диагностика разведения близких вопросов в sleep-bench (selective_sws arm).

Воспроизводит selective-плечо `probe_sleep_stress`, но печатает по каждому факту:
  * точный ответ после сна,
  * совпал ли он с ожидаемым,
  * владельца ближайшего DG-ключа (какой факт его создал) и margin top1-top2,
  * сколько DG-синапсов было создано на факт (1 = близкие вопросы слились).

Usage:
    python -m docs.archive.connectome.tools.sleep_close_diag --checkpoint runs/connectome/enru16k_large_v3.pt \
        --out reports/sleep_close_diag_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from docs.archive.connectome.corpus import GPT2Codec  # noqa: E402
from docs.archive.connectome.probes import _clear_plastic, _eval_qa, _restore_plastic, _snapshot_plastic  # noqa: E402
from docs.archive.connectome.model import SpikingConnectome  # noqa: E402


def build_facts(n_facts: int, n_noise: int):
    colors = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "silver", "gold"]
    rooms = ["kitchen", "garden", "office", "cellar", "attic", "lab", "hall", "garage", "porch", "tower"]
    names = ["Alex", "Ben", "Cara", "Dan", "Eva", "Finn", "Grace", "Hugo", "Iris", "Jack"]
    facts = []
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
    noise_overlap = [(f"Which vials does unit {i+10} use?", " brown dust.") for i in range(n_noise)]
    noise_independent = [(f"Ambient telemetry ping number {i+100}?", " static noise.") for i in range(n_noise)]
    return facts, noise_overlap, noise_independent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-facts", type=int, default=50)
    ap.add_argument("--n-noise", type=int, default=30)
    ap.add_argument("--dg-merge", type=float, default=None)
    ap.add_argument("--tokenizer-dir", default="runs/tokenizers/enru_16k")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    codec = GPT2Codec(tokenizer_dir=args.tokenizer_dir)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = SpikingConnectome.from_checkpoint(ckpt, "cpu").eval()
    if args.dg_merge is not None:
        from dataclasses import replace
        model.cfg = replace(model.cfg, dg_merge_threshold=float(args.dg_merge))
        print(f"dg_merge_threshold -> {model.cfg.dg_merge_threshold}")
    facts, noise_overlap, noise_independent = build_facts(args.n_facts, args.n_noise)
    snap = _snapshot_plastic(model)
    try:
        _clear_plastic(model)
        ts = 1
        fact_keys: list[torch.Tensor] = []
        merged: list[bool] = []
        mid = len(facts) // 2
        n_mid = len(noise_overlap) // 2
        for p, a, _ in facts[:mid]:
            before = len(model._dg_synapses)
            model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                     lr=0.85, salience=1.0, tagged=True, timestamp=ts)
            ts += 1
            fact_keys.append(model._dg_synapses[-1]["key"].clone() if len(model._dg_synapses) > before
                             else torch.zeros(model.spike_key_dim))
            merged.append(len(model._dg_synapses) == before)
        for p, a in noise_overlap[:n_mid]:
            model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                     lr=0.65, store_ca3=False, salience=0.2, tagged=False, timestamp=ts)
            ts += 1
        for p, a in noise_independent[:n_mid]:
            model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                     lr=0.06, store_ca3=False, salience=0.1, tagged=False, timestamp=ts)
            ts += 1
        rep1 = model.sleep_consolidate(codec.encode, current_ado=0.4, swr_ado_threshold=0.05,
                                       sws_mode="selective", replay_lr=0.35, max_replay_episodes=args.n_facts)
        for p, a, _ in facts[mid:]:
            before = len(model._dg_synapses)
            model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                     lr=0.85, salience=1.0, tagged=True, timestamp=ts)
            ts += 1
            fact_keys.append(model._dg_synapses[-1]["key"].clone() if len(model._dg_synapses) > before
                             else torch.zeros(model.spike_key_dim))
            merged.append(len(model._dg_synapses) == before)
        for p, a in noise_overlap[n_mid:]:
            model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                     lr=0.65, store_ca3=False, salience=0.2, tagged=False, timestamp=ts)
            ts += 1
        for p, a in noise_independent[n_mid:]:
            model.teach_episode_live(codec.encode(p), codec.encode(a), text=p, answer_text=a,
                                     lr=0.06, store_ca3=False, salience=0.1, tagged=False, timestamp=ts)
            ts += 1
        rep2 = model.sleep_consolidate(codec.encode, current_ado=0.4, swr_ado_threshold=0.05,
                                       sws_mode="selective", replay_lr=0.35, max_replay_episodes=args.n_facts)

        # Карта владельцев DG-синапсов после сна: ключ -> индекс факта (или -1 шум).
        keys = torch.stack([e["key"] for e in model._dg_synapses]) if model._dg_synapses else None
        owners = []
        for k in fact_keys:
            owner = -1
            if keys is not None and k.norm() > 0:
                sims_own = keys @ F.normalize(k, dim=0)
                j = int(sims_own.argmax().item())
                if float(sims_own[j]) > 0.999:
                    owner = j
            owners.append(owner)

        per_fact = []
        exact = key_hit = 0
        key_to_fact = {j: i for i, j in enumerate(owners) if j >= 0}
        for i, (p, a, kw) in enumerate(facts):
            st = model.init_state(1)
            for tid in codec.encode(p):
                _, st, _ = model.step_live(tid, st, use_ca3=True)
            q = F.normalize(model._spike_raster_key(st.last_spikes), dim=0)
            top = None
            if keys is not None and q.norm() > 0:
                sims = keys @ q
                vals, idx = torch.topk(sims, k=min(3, len(sims)))
                top = {
                    "sims": [round(float(v), 4) for v in vals.tolist()],
                    "owners": [key_to_fact.get(j, -1) for j in idx.tolist()],
                }
            ev = _eval_qa(model, codec, p, a, use_ca3=True)
            first = None
            if st.last_logits is not None:
                lg = st.last_logits.float()
                if lg.ndim == 2:
                    lg = lg[0]
                if lg.numel() > 0:
                    eos = int(model.cfg.eos_token_id)
                    t0 = int(codec.encode(a)[0])
                    topv, topi = torch.topk(lg, min(5, lg.numel()))
                    top5_list = []
                    for idx_item in range(topv.shape[0] if topv.ndim > 0 else 1):
                        val_t = topv[idx_item] if topv.ndim > 0 else topv
                        idx_t = topi[idx_item] if topi.ndim > 0 else topi
                        v_scalar = float(val_t.item())
                        t_scalar = int(idx_t.item())
                        top5_list.append([t_scalar, codec.decode([t_scalar]), round(v_scalar, 2)])
                    eos_val = float(lg[eos].item()) if lg.numel() > eos else 0.0
                    t0_val = float(lg[t0].item()) if lg.numel() > t0 else 0.0
                    first = {
                        "top5": top5_list,
                        "eos_logit": round(eos_val, 2),
                        "eos_rank": int((lg > eos_val).sum().item()) + 1 if lg.numel() > eos else 1,
                        "t0": [t0, codec.decode([t0])],
                        "t0_logit": round(t0_val, 2),
                        "t0_rank": int((lg > t0_val).sum().item()) + 1 if lg.numel() > t0 else 1,
                        "active": [{
                            "fact": key_to_fact.get(j, -1),
                            "sim": round(float(sims[j]), 4),
                            "w_t0": round(float(model._dg_synapses[j]["weights"].get(t0, 0.0)), 3),
                            "top_weights": [[codec.decode([int(tk)]), round(float(wv), 2)]
                                            for tk, wv in sorted(model._dg_synapses[j]["weights"].items(), key=lambda kv: -kv[1])[:5]],
                        } for j in (keys @ q >= float(model._dg_threshold)).nonzero().flatten().tolist()] if keys is not None and q.numel() > 0 else [],
                    }
            ok_exact = ev["reply"].strip() == a.strip()
            ok_kw = kw in ev["reply"]
            exact += int(ok_exact)
            key_hit += int(ok_kw)
            per_fact.append({
                "i": i, "question": p, "expected": a.strip(), "reply": ev["reply"],
                "exact": ok_exact, "key_hit": ok_kw, "nll": ev["nll"],
                "dg_merged_into_existing": merged[i], "dg_owner_after_sleep": owners[i],
                "top_sims": top,
                "first": first,
            })
        out = {
            "n_facts": args.n_facts,
            "exact": exact,
            "key_hit": key_hit,
            "dg_synapses_created_per_fact": len(fact_keys),
            "dg_merged_count": int(sum(merged)),
            "dg_synapses_after_sleep": len(model._dg_synapses),
            "sleep1": {k: rep1.get(k) for k in ("sws_dg_synapses", "sws_dg_pruned", "sws_protected_synapses",
                                                "swr_replayed")},
            "sleep2": {k: rep2.get(k) for k in ("sws_dg_synapses", "sws_dg_pruned", "sws_protected_synapses",
                                                "swr_replayed")},
            "failures": [f for f in per_fact if not f["exact"]],
            "per_fact": per_fact,
        }
        print(json.dumps({k: v for k, v in out.items() if k != "per_fact"}, ensure_ascii=False))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            print("written", args.out)
    finally:
        _restore_plastic(model, snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
