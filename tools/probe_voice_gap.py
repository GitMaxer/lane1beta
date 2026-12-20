"""Paired speech onset experiment. Observe pre-reset potentials and replay spatial addresses."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("series", type=Path, help="Last item is the intervention prompt")
    parser.add_argument("--track-latches", action="store_true")
    args = parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    import torch.nn.functional as F
    from ziwago.core.neuron import USNeuronPool
    torch.set_grad_enabled(False)
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = data["cfg"]
    core = voice.build(cfg)
    voice.restore(core, data, "native")
    loop = core.spiking_language_loop
    if not hasattr(loop, "trace_control"):
        raise ValueError("Requires the compact coincidence profile")
    def active_pools():
        return [col.pyr for col in core.moe_cortex.columns]
    initial = voice.fingerprint(loop.w_projector)
    series = [prompt for prompt, _ in voice.read(args.series)]
    tick_rows, tokens, transitions = [], [], []
    original_step = USNeuronPool.step
    original_predict = type(loop).predict

    def observe_neuron(pool, *a, **k):
        pools = active_pools()
        if pool not in pools:
            return original_step(pool, *a, **k)
        # v_s_pre_reset is *after* the metabolic latch. Use the existing
        # comparator instrument to avoid counting the clamped soma as a spike.
        original_capture = k.get("capture_refractory_dwell", False)
        k["capture_refractory_dwell"] = True
        if args.track_latches:
            previous = pool.down_phase_mask.clone()
            energy = pool.energy.clone()
            strength = a[0].abs() + a[1].abs()
        out = original_step(pool, *a, **k)
        if args.track_latches:
            if not pool.enable_elif_metabolic_gate:
                raise RuntimeError("Missing cortical latch")
            def addresses(mask):
                return mask.flatten().nonzero().flatten().tolist()
            entered = pool.down_phase_mask & ~previous
            left = previous & ~pool.down_phase_mask
            weak = strength < pool.wake_cue_threshold
            exhausted = energy < pool.theta_down_atp
            restored = energy >= pool.theta_up_atp
            if not torch.equal(left, previous & restored & ~weak):
                raise RuntimeError("Wake accounting mismatch")
            if (entered & ~exhausted & ~weak).any():
                raise RuntimeError("Unexpected inhibitory entry")
            transitions.append(dict(
                tick=int(core.moe_cortex.global_clock_tick), column=pools.index(pool),
                energy_entry=addresses(entered & exhausted),
                inhibitory_entry=addresses(entered & ~exhausted),
                left=addresses(left), active=int(pool.down_phase_mask.sum()),
                ready_but_weak=int((previous & restored & weak).sum()),
                wake_threshold=float(pool.wake_cue_threshold),
                strength_max=float(strength.max()), energy_min=float(energy.min()),
                exit_energy=float(pool.theta_up_atp)))
        summary = out.refractory_dwell_summary
        if not original_capture:
            out.refractory_dwell_summary = None
        gap = out.theta_eff - out.v_s_pre_reset
        tick_rows.append(dict(tick=core.moe_cortex.global_clock_tick,
                              column=pools.index(pool), post_latch_gap_min=float(gap.min()),
                              post_latch_above=int((gap < 0).sum()),
                              above=summary["supra_count"],
                              blocked=summary["refractory_blocked_supra_count"],
                              metabolic=summary["metabolic_blocked_supra_count"],
                              down=int(pool.down_phase_mask.sum()),
                              wake_inputs=int(((a[0].abs()+a[1].abs()) >= pool.wake_cue_threshold).sum()),
                              spikes=int(out.s.count_nonzero()), calcium=float(out.ca.mean()),
                              energy=float(out.energy.mean()), inhibition=float(pool.last_i_inh.mean())))
        return out

    def observe_decision(sll, out, token_ids, *a, **k):
        score = original_predict(sll, out, token_ids, *a, **k)
        count = len(sll.last_mesh_vector_tick_ids)
        window = set(sll.last_mesh_vector_tick_ids)
        samples = [v for v in tick_rows if v["tick"] in window]
        if not window or window != {v["tick"] for v in samples}:
            raise RuntimeError(f"Unobserved physical tick {window}, got {len(samples)} steps")
        item = dict(ticks=count, columns=samples, event=sll.last_spike_nonzero)
        if item["event"]:
            # Replay only the population block with a permutation of addresses.
            # No change of energy, FF, previous trace, tick order, or rates.
            activity = sll.last_mesh_population_ticks
            def decode(signal):
                vectors = torch.stack([x @ sll.mesh_vector_encoder for x in signal])
                bins = F.adaptive_avg_pool1d(vectors.T[None], sll.temporal_bins)[0].T
                x = sll.last_features.clone()
                x[384:512] = bins.mean(0) @ sll.temporal_encoder
                return x @ sll.w_projector[:, [sll.token_to_col[t] for t in token_ids]]
            torch.testing.assert_close(decode(activity), score)
            alternative = decode(activity.roll(1, dims=1))
            item.update(winner=int(token_ids[int(score.argmax())]),
                        rotated=int(token_ids[int(alternative.argmax())]),
                        shift=float((alternative-score).norm()))
        tokens.append(item)
        return score

    def trial(prompt, arm):
        tokens.clear()
        tick_rows.clear()
        result = voice.generate(core, prompt, cfg, 32, continuous=True)
        if [t["ticks"] for t in tokens] != result["ticks"]:
            raise RuntimeError("Completion trace and physical observation disagree")
        voice.record(stage="trial", arm=arm, observations=tokens, **result)
        if args.track_latches:
            voice.record(stage="latches", arm=arm, transitions=transitions)
            transitions.clear()

    def state():
        return (int(core.chemistry.tick), voice.fingerprint(
            torch.get_rng_state(), *(x for col in active_pools() for x in
                                     (col.v_s, col.theta, col.ca, col.energy, col.refr))))

    # Evaluation binds each pool's step to a read-only wrapper at entry.
    # Install observers first so the wrapper still protects the real call.
    with patch.object(USNeuronPool, "step", observe_neuron), \
            patch.object(type(loop), "predict", observe_decision), core.evaluation_context():
        if args.track_latches and any(p.down_phase_mask.any() for p in active_pools()):
            raise RuntimeError("Initial down state needs a left-censored entry history")
        for prompt in series[:-1]:
            trial(prompt, "prefix")
        parent = state()
        window = int(core.life.cfg.ticks_per_token)
        for delay in (0, window, window * (1 + cfg["recovery"])):
            with core.evaluation_context():
                if delay:
                    core.step(dt_ms=delay)
                voice.record(stage="onset", delay=delay, parent=parent, state=state())
                trial(series[-1], str(delay))
            if state() != parent or voice.fingerprint(loop.w_projector) != initial:
                raise RuntimeError("Branch rollback failed")
    voice.record(stage="checked", W=initial, frozen=voice.frozen(core), parent=parent)


if __name__ == "__main__":
    main()
