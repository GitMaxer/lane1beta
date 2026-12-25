#!/usr/bin/env python3
"""Measure first-tick handoff of the *native SpikingConnectome* (not flat SLL).

The default tiny experiment trains only outside the organism, then serializes
and reloads the same learned tensors under another constructor RNG seed.  A
fixed-chemistry reference is compared at every token and in every zone.  The
natural physiology and deliberate reset controls are NOT equivalence tests.
This is a synthetic token fixture, not evidence of semantic competence or of
parity for the legacy 16x1024 Coincidence SLL knowledge pack.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.archive.connectome import ChemModulation, SpikingConnectome, make_preset


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _digest(model: SpikingConnectome) -> str:
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        for part in (key, str(value.dtype), str(tuple(value.shape))):
            h.update(part.encode("utf-8") + b"\0")
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _fixture(vocab: int, starts: list[int], length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Exclude reserved EOS in this synthetic next-token task (fixture uses
    # an explicit EOS at vocab-1). Starts are disjoint between train and eval.
    seq = (torch.tensor(starts, device=device)[:, None] + torch.arange(length + 1, device=device)[None, :]) % (vocab - 1)
    return seq[:, :-1], seq[:, 1:]


@torch.no_grad()
def _stream(model: SpikingConnectome, ids: torch.Tensor, *, chemistry: ChemModulation,
            reset: bool = False, natural: bool = False) -> dict[str, Any]:
    device = next(model.parameters()).device
    state = model.init_state(1, chem=chemistry)
    logits, spikes, rates = [], [], []
    total_ticks = 0
    _sync(device)
    started = time.perf_counter()
    for token in ids:
        if reset:
            state = model.init_state(1, chem=chemistry)
        before = state.tick_idx
        out, state, info = model.step_live(token, state,
            chem=None if natural else chemistry, use_ca3=False,
            allow_deliberation=False, update_physiology=natural,
            adaptive_ne=natural, update_homeostasis=False)
        total_ticks += state.tick_idx - before
        logits.append(out.detach())
        spikes.append([s.detach() for s in state.last_spikes])
        rates.append([float((s != 0).float().mean()) for s in state.last_spikes])
    _sync(device)
    return {"logits": torch.stack(logits, dim=1), "spikes": spikes, "rates": rates,
            "ticks": total_ticks, "seconds": time.perf_counter() - started,
            "atp": state.chem.atp, "ado": state.chem.ado, "ne": state.chem.ne}


@torch.no_grad()
def _measure(model: SpikingConnectome, ids: torch.Tensor, targets: torch.Tensor,
             *, atol: float) -> dict[str, Any]:
    model.eval()
    chem = ChemModulation()
    device = next(model.parameters()).device
    _sync(device)
    t0 = time.perf_counter()
    reference, _, details = model.forward_sequence(ids, chem=chem, capture_spikes=True)
    _sync(device)
    ref_seconds = time.perf_counter() - t0
    rows = {kind: [_stream(model, row, chemistry=chem, reset=kind == "reset_every_token",
                           natural=kind == "evolving_chemistry") for row in ids]
            for kind in ("matched_fixed", "reset_every_token", "evolving_chemistry")}
    controls = {}
    for kind, streams in rows.items():
        live = torch.cat([s["logits"] for s in streams], 0)
        diff = (reference.float() - live.float()).abs()
        exact = reference.argmax(-1) == live.argmax(-1)
        zone_metrics = {}
        for index, zone in enumerate(model.zones):
            raster = details["_rasters"][zone.spec.name]
            actual = torch.cat([torch.stack([s[index] for s in row["spikes"]], 1)
                                for row in streams], 0)
            rates_expected = (raster != 0).float().mean(-1)
            rates_actual = (actual != 0).float().mean(-1)
            zone_metrics[zone.spec.name] = {
                "spike_mismatches": int((raster != actual).sum()),
                "spike_elements": raster.numel(),
                "first_tick_mismatches": int((raster[:, 0] != actual[:, 0]).sum()),
                "reference_rate_min": float(rates_expected.min()),
                "reference_rate_max": float(rates_expected.max()),
                "live_rate_min": float(rates_actual.min()),
                "live_rate_max": float(rates_actual.max()),
                "rate_outside_observed_envelope": int(((rates_actual < rates_expected.min()) | (rates_actual > rates_expected.max())).sum()),
            }
        ticks = sum(r["ticks"] for r in streams)
        seconds = sum(r["seconds"] for r in streams)
        first_ok = bool((diff[:, 0] <= atol).all() and exact[:, 0].all()) and all(z["first_tick_mismatches"] == 0 for z in zone_metrics.values())
        all_ok = bool((diff <= atol).all() and exact.all()) and all(z["spike_mismatches"] == 0 for z in zone_metrics.values())
        controls[kind] = {"max_abs_diff": float(diff.max()), "first_tick_max_abs_diff": float(diff[:, 0].max()),
                          "top1_matches": int(exact.sum()), "positions": exact.numel(),
                          "first_tick_pass": first_ok, "all_ticks_pass": all_ok,
                          "live_nll": float(F.cross_entropy(live.flatten(0, 1), targets.flatten())),
                          "zones": zone_metrics, "ticks": ticks, "seconds": seconds,
                          "seconds_per_tick": seconds / ticks if ticks else None,
                          "final_chemistry": [{k: r[k] for k in ("atp", "ado", "ne")} for r in streams]}
    return {"reference_nll": float(F.cross_entropy(reference.flatten(0, 1), targets.flatten())),
            "reference_seconds": ref_seconds, "controls": controls}


def run(seed: int = 17, steps: int = 8, device_name: str = "cpu", atol: float = 1e-4,
        checkpoint: Path | None = None) -> dict[str, Any]:
    if not (0 <= steps <= 1000) or not (0 < atol <= 0.1):
        raise ValueError("Invalid step count or tolerance")
    device = torch.device(device_name)
    torch.manual_seed(seed)
    if checkpoint:
        if steps:
            raise ValueError("Set steps=0 to evaluate an existing checkpoint without retraining")
        model = SpikingConnectome.from_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=True), map_location=device)
    else:
        model = SpikingConnectome(make_preset("micro", d_model=32, d_ff=64,
            n_heads=4, vocab_size=64, eos_token_id=63, dropout=0.0, plastic_rank=8)).to(device)
    if model.cfg.vocab_size < 32 or model.cfg.eos_token_id != model.cfg.vocab_size - 1:
        raise ValueError("Synthetic fixture requires vocabulary >=32 and terminal EOS")
    train, labels = _fixture(model.cfg.vocab_size, [1, 3, 5, 7], 8, device)
    heldout, targets = _fixture(model.cfg.vocab_size, [17, 21], 8, device)
    initial = _measure(model, heldout, targets, atol=atol)
    losses = []
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model.forward_sequence(train, targets=labels, collect_stats=False)
        if loss is None or not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    _sync(device)
    elapsed = time.perf_counter() - t0 if steps else 0.0
    model.eval()
    external_measure = _measure(model, heldout, targets, atol=atol)
    sha = _digest(model)
    serialized = io.BytesIO()
    t0 = time.perf_counter()
    torch.save(model.export_checkpoint(), serialized)
    serialized.seek(0)
    torch.manual_seed(seed + 1009)
    imported = SpikingConnectome.from_checkpoint(torch.load(serialized, map_location="cpu", weights_only=True), map_location=device).eval()
    _sync(device)
    transfer_seconds = time.perf_counter() - t0
    same = _digest(imported) == sha
    after = _measure(imported, heldout, targets, atol=atol)
    fixed = after["controls"]["matched_fixed"]
    nll_delta = after["reference_nll"] - external_measure["reference_nll"]
    zero = same and fixed["all_ticks_pass"] and abs(nll_delta) <= atol
    # Separate local DG learning experiment, not part of assimilation. No
    # pretrain parameter update during warmup; learning intentionally starts
    # only after the handoff check. Check unrelated probes, not just target.
    prompt, answer = [11, 12, 13], [29]
    def target_nll() -> float:
        p = torch.tensor([prompt], device=device)
        with torch.no_grad():
            return float(-F.log_softmax(imported.forward_sequence(p, collect_stats=False)[0][0, -1].float(), dim=-1)[answer[0]])
    before_nll = target_nll()
    t0 = time.perf_counter()
    teaching = imported.teach_episode_live(prompt, answer, lr=.8, store_ca3=False)
    _sync(device)
    teach_seconds = time.perf_counter() - t0
    after_nll = target_nll()
    post = _measure(imported, heldout, targets, atol=atol)
    delta = post["controls"]["matched_fixed"]["live_nll"] - fixed["live_nll"]
    # A missing pass is censored, *not* falsely reported as zero ticks.
    return {"scope": "native SpikingConnectome synthetic token fixture; not 16x1024 flat SLL, not semantic learning",
            "device": str(device), "torch": str(torch.__version__), "seed": seed, "import_seed": seed + 1009,
            "atol": atol, "training_rule": "surrogate_gradient_adamw" if steps else "checkpoint_rule_unknown" if checkpoint else "untrained",
            "live_assimilation_mode": "chemistry_gain_only", "steps": steps, "train_positions": train.numel() * steps,
            "pretrain_seconds": elapsed, "losses": losses, "checkpoint_sha256_state_dict": sha,
            "exact_state_dict_after_import": same, "serialization_and_load_seconds": transfer_seconds,
            "before_pretrain": initial, "before_export": external_measure, "after_import": after,
            "assimilation": {"x_ticks": 0 if zero else None, "result": "matched_fixture_zero_warmup" if zero else "not_established",
                             "external_to_import_nll_delta": nll_delta, "cost_seconds": 0.0 if zero else None,
                             "pretrain_plus_transfer_seconds": elapsed + transfer_seconds,
                             "first_tick_pass": fixed["first_tick_pass"]},
            "post_handoff_learning": {"target_nll_before": before_nll, "target_nll_after": after_nll,
                "target_improved": after_nll < before_nll, "unrelated_nll_delta": delta,
                "preserved_at_tolerance": delta <= atol, "tokens_taught": teaching["tokens_taught"],
                "tokens_attempted": teaching["tokens_attempted"], "tokens_skipped": teaching["tokens_skipped"],
                "seconds": teach_seconds, "state_dict_preserved": _digest(imported) == sha}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.seed, args.steps, args.device, args.atol, args.checkpoint)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
