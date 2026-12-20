"""Paired first-decision interventions on a disposable voice model only.

Each intervention replaces a measured dynamic compartment within a transaction.
No spontaneous spikes are injected, no weights are modified, no results
are used as model inputs. Run via tools/limited_run.py, CPU only.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_voice as voice


def sections(moe):
    from ziwago.cortex.moe_cortex import export_runtime_paths
    paths = moe._dynamic_state_paths(include_synapse_matrices=False)
    fast = {"v_s", "v_d", "v_a", "theta", "refr", "ca", "noise", "m_gate",
            "m_baseline", "apical_error", "down_phase_mask"}
    masks = {
        "mesh": lambda p: p[:2] == ("synaptic_mesh", "population_state"),
        "pyr": lambda p: p[0] == "columns" and p[2] == "pyr" and p[-1] in fast,
        "dendrite": lambda p: p[0] == "columns" and p[2] == "dendrite",
        "synapses": lambda p: p[0] == "columns" and p[2] in {"w_ff", "w_fb", "w_rec"}
                              and p[-1] in {"u_syn", "stp_gain", "eligibility", "z_pre", "z_post"},
        "columns": lambda p: p[0] == "columns" and p[2] != "tick_ladder"
                             and p[-1] not in {"w_pv_in", "w_sst_in", "learning_enabled", "externally_clocked"},
        "voltage": lambda p: p[0] == "columns" and p[2] == "pyr" and p[-1] in {"v_s","v_d","v_a"},
    }
    return {k: export_runtime_paths(moe, [p for p in paths if fun(p)]) for k, fun in masks.items()}


def first(core, cfg, prompt, reference):
    import torch
    start = int(core.chemistry.tick)
    core.moe_cortex.release_fast_spike_adaptation()
    q, poles, _ = core._prepare_language_query(
        prompt, core.compute_stimulus_vec64(core.encode_text(prompt)), fast=True)
    core.son_column.reset_for_new_stimulus(q, initial_epistemic_drive=1.0)
    q = core._decoder_query(q, poles)
    ids, logits, out, _ = core._language_token_distribution(
        q, [], 0, mesh_recovery_extra_windows=cfg["recovery"])
    loop = core.spiking_language_loop
    target = core.encode_text(reference)[0]
    order = [ids[i] for i in logits.argsort(descending=True).tolist()]
    available = bool(ids) and loop.last_spike_nonzero
    return dict(start=start, end=int(core.chemistry.tick), poles=core.last_selected_ca3_pole_indices,
                query=voice.fingerprint(q), input=voice.fingerprint(out.presented_input),
                ticks=list(loop.last_mesh_vector_tick_ids), spikes=loop.last_zonal_spike_count,
                winners=loop.last_mesh_winner_count, rank=order.index(target)+1 if available else None,
                output=core.decode_token(order[0]) if available else None,
                features=voice.fingerprint(loop.last_features)), loop.last_features.clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--rollout", action="store_true",
                        help="Measure the full response, not just its first decision")
    args = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    from ziwago.cortex.moe_cortex import load_runtime_paths
    torch.set_grad_enabled(False)
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = data["cfg"]
    core = voice.build(cfg)
    voice.restore(core, data, "native")
    pairs = voice.read(Path(__file__).with_name("voice_eval.json"))
    with core.evaluation_context():
        cold = sections(core.moe_cortex)
        rng = torch.get_rng_state()
        targets = [pairs[i] for i in (1, 2, 3)]
        base = {}
        for prompt, answer in ([] if args.rollout else targets):
            with core.evaluation_context():
                row, base[prompt] = first(core, cfg, prompt, answer)
                voice.record(stage="cold", prompt=prompt, **row)
        out = voice.generate(core, pairs[0][0], cfg, 16, continuous=True)
        voice.record(stage="prior_turn", **out)
        prior_clock = int(core.chemistry.tick)
        groups = (("warm", "voltage", "columns") if args.rollout else
                  ("warm", "rng", "mesh", "dendrite", "synapses", "voltage", "pyr",
                   "columns", "columns+mesh", "columns+mesh+rng", "warm"))
        for group in groups:
            for prompt, answer in targets:
                with core.evaluation_context():
                    for part in group.split("+"):
                        if part == "rng":
                            torch.set_rng_state(rng)
                        elif part != "warm":
                            load_runtime_paths(core.moe_cortex, cold[part])
                    if args.rollout:
                        result = voice.generate(core, prompt, cfg, 16, continuous=True)
                        gold = core.encode_text(answer) + [core.eos_token_id]
                        voice.record(stage=group, prior_clock=prior_clock,
                                     exact=result["ids"] == gold, gold=gold, **result)
                    else:
                        row, feature = first(core, cfg, prompt, answer)
                        voice.record(stage=group, prompt=prompt,
                                     cosine=float(torch.cosine_similarity(feature, base[prompt], dim=0)), **row)
                if int(core.chemistry.tick) != prior_clock:
                    raise RuntimeError("Probe leaked cortical time")
    if voice.frozen(core) != data["frozen"]:
        raise RuntimeError("Frozen pathways changed")


if __name__ == "__main__":
    main()
