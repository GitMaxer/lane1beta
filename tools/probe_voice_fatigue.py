"""Measure real pre-reset voltage and energy at each step of a free voice session."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_voice as v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    v.verify_limiter()
    sys.path.insert(0, str(v.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    core = v.build(data["cfg"])
    v.restore(core, data, "native")
    cols = core.moe_cortex.columns
    pool_type = type(cols[0].pyr)
    owners = {id(col.pyr):i for i,col in enumerate(cols)}
    original = pool_type.step
    calls = []

    def step(pool, *args, **kwargs):
        if id(pool) not in owners:
            return original(pool, *args, **kwargs)
        refractory = pool.refr > 0
        out = original(pool, *args, **kwargs)
        gap = out.theta_eff - out.v_s_pre_reset
        down = pool.down_phase_mask
        free = ~(refractory | down)
        calls.append(dict(zone=owners[id(pool)], tick=int(core.chemistry.tick),
            threshold=float(out.theta_eff.mean()), voltage=float(out.v_s_pre_reset.mean()),
            gap=float(gap.mean()), best=float(gap[free].min()) if free.any() else None,
            refractory=int(refractory.sum()), down=int(down.sum()), cells=down.numel(),
            atp=float(pool.energy.mean()), ado=float(pool.ado_i.mean()),
            ff=float(pool.last_i_ff.mean()), inh=float(pool.last_i_inh.mean()),
            actual=int(out.s.count_nonzero())))
        return out

    loop_type = type(core.spiking_language_loop)
    predict = loop_type.predict

    def observe(loop, out, ids, *args, **kwargs):
        y = predict(loop, out, ids, *args, **kwargs)
        ticks = loop.last_mesh_vector_tick_ids
        v.record(stage="measurement", turn=turn, position=len(positions),
                 physical=list(ticks), chemistry_tick=int(core.chemistry.tick),
                 phase=core.chemistry.phase,
                 calls=calls[-len(ticks)*len(cols):], winners=loop.last_mesh_winner_count,
                 raw_count=loop.last_zonal_spike_count, features=loop.feature_component_telemetry())
        positions.append(len(ticks))
        calls.clear()
        return y

    with patch.object(pool_type, "step", step), patch.object(loop_type, "predict", observe):
        with core.evaluation_context():
            for turn,(prompt,_) in enumerate(v.read(args.suite)):
                positions = []
                calls.clear()
                response = v.generate(core,prompt,data["cfg"],32,continuous=True)
                v.record(stage="response", turn=turn, **response)


if __name__ == "__main__":
    main()
