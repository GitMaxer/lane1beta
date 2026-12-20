"""Bounded full-stack instrument. CPU wall timings, nested calls charged only once."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from functools import wraps
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_voice as voice
sys.path.insert(0, str(voice.ROOT))


class Meter:
    def __init__(self):
        self.stack = []
        self.table = defaultdict(lambda: [0, 0, 0])

    @contextmanager
    def scope(self, key):
        self.stack.append(0)
        t = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - t
            inner = self.stack.pop()
            if self.stack:
                self.stack[-1] += elapsed
            row = self.table[key]
            row[0] += 1
            row[1] += elapsed
            row[2] += elapsed - inner

    def wrap(self, cls, name):
        fn = getattr(cls, name)
        @wraps(fn)
        def timed(*args, **kwargs):
            with self.scope(cls.__name__ + "." + name):
                return fn(*args, **kwargs)
        return patch.object(cls, name, timed)

    def report(self, stage, **fields):
        voice.record(stage=stage, timings_ms={k:[n, round(t/1e6, 4), round(e/1e6, 4)]
                     for k,(n,t,e) in sorted(self.table.items(), key=lambda p:-p[1][2])}, **fields)
        self.table.clear()


def instrument(meter, core, ctx):
    c = core.moe_cortex.columns[0]
    for obj, names in [
        (core, "_prepare_language_query _language_token_distribution"),
        (core.life, "present tick present_fast record_credit"),
        (core.moe_cortex, "step forward export_dynamic_state_dict load_dynamic_state_dict"),
        (c, "step inject_apical_error _advance_synaptic_clock"),
        (c.w_ff, "drive drive_pdsr consolidate_tagged learn advance_time"),
        (c.pyr, "step"), (c.dendrite, "step"), (core.chemistry, "tick_update update"),
        (core.moe_cortex.synaptic_mesh, "integrate learn"),
        (core.spiking_language_loop, "step predict learn learn_prediction cortical_features ensure_tokens"),
        (core.dendritic_plateau_readout, "learn_batch train_batch")]:
        for name in names.split():
            if callable(getattr(type(obj), name, None)):
                ctx.enter_context(meter.wrap(type(obj), name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=voice.ROOT/"data/hf/dolly15k/databricks-dolly-15k.jsonl")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--mode", choices=["population","coincidence"], default="population")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--production", action="store_true",help="unmodified Flat constructor, native dimensions and physiology")
    parser.add_argument("--dense", action="store_true",help="control with dense dendritic cooperation")
    a = parser.parse_args()
    voice.verify_limiter()
    cfg = dict(width=a.width, seed=42, representation=a.mode, recovery=6, first_event=True)
    m = Meter()
    with m.scope("initialize"):
        import torch
        import numpy as np
        import random
        torch.random.default_generator.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        from ziwago.app.data import TokenizedDialogPair
        if a.production:
            if a.mode!="population":
                raise ValueError("Production probe uses default representation")
            from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            core=ZiwagoPureSynapticDialogueOrganismV14(voice.ROOT,workers=1,cpu_threads=1,seed=42)
            cfg=dict(seed=42,width=core.moe_cortex.neurons_per_column,columns=core.moe_cortex.n_columns,
                     recovery=0,representation="population",production=True)
        else:
            core = voice.build(cfg)
    loop = core.spiking_language_loop
    with m.scope("read_encode"):
        pairs, rows = [], []
        with a.source.open(encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if obj.get("context") or len(obj["response"])>60:
                    continue
                q, r = obj["instruction"], obj["response"]
                x,y = core.encode_text(q),core.encode_text(r)
                if 2 <= len(y) <= 10 and len(x)<=32:
                    pairs.append(TokenizedDialogPair("dolly15k",x,y))
                    rows.append((q,r))
                    if len(rows) == a.pairs:
                        break
    if len(rows)!=a.pairs:
        raise ValueError("Insufficient profile data")
    def fingerprint():
        return dict(mesh=voice.frozen(core),W=voice.fingerprint(loop.w_projector),
                    cortex=voice.fingerprint(*(w for c in core.moe_cortex.columns
                        for syn in (c.w_ff,c.w_fb,c.w_rec)
                        for w in (syn.w_slow,syn.w_fast,syn.eligibility,syn.u_syn))))
    m.report("init", cfg=cfg, source=a.source.name, pairs=rows,dense_control=a.dense,
             inputs=[len(p.stimulus_ids) for p in pairs], targets=[len(p.response_ids)+1 for p in pairs])
    with ExitStack() as ctx:
        if a.dense:
            from ziwago.core.synapse import GenesisSynapse
            ctx.enter_context(patch.object(GenesisSynapse,"_cooperative_drive",
                                           lambda self, x: x @ self.branch_kernel))
        instrument(m,core,ctx)
        with m.scope("vocab"):
            loop.ensure_tokens(sorted(core._id_to_token_raw))
        m.report("vocab", columns=len(loop.token_ids), width=loop.d_features, hashes=fingerprint())
        for i,p in enumerate(pairs):
            count=loop.neural_spike_tokens
            t=core.chemistry.tick
            w=voice.fingerprint(loop.w_projector)
            frozen=voice.frozen(core)
            with m.scope("wave"):
                if a.mode=="population" or a.online:
                    stats=core.train_wave_with_neuromodulator_reward([p], wave_idx=i+1)
                    result={k:stats.get(k) for k in ("pair_training_status_counts","module_updates",
                        "spiking_zonal_event_tokens","spiking_mesh_winner_tokens","synaptic_mesh_update_norm_sum",
                        "spiking_mesh_vector_encoder_applied_delta_norm_sum","spiking_temporal_encoder_applied_delta_norm_sum")}
                else:
                    class Counter:
                        def observe(self, loop, tid):
                            return bool(loop.last_spike_nonzero)
                    voice.collect(core,cfg,[rows[i]],[p.response_ids+[core.eos_token_id]],Counter(),False)
                    result={"forward_only":True}
            m.report("wave",index=i, ticks=core.chemistry.tick-t, replay=len(core.life.replay),
                     fresh_delta=loop.neural_spike_tokens-count, W_changed=voice.fingerprint(loop.w_projector)!=w,
                     encoder_or_mesh_changed=frozen!=voice.frozen(core), result=result,hashes=fingerprint())
        with m.scope("generate"):
            with core.evaluation_context():
                with m.scope("decode"):
                    gen=voice.generate(core,rows[0][0],cfg,6,continuous=True)
                voice.record(stage="before_rollback",ids=gen["ids"],ticks=gen["ticks"],answer=gen["answer"])
        m.report("free", **gen)
        if core.life.replay:
            before=len(core.life.replay)
            with m.scope("sleep_probe"):
                core.chemistry.request_sleep()
                for j in range(int(core.life.cfg.replay_interval_ms)+2):
                    core.life.tick(core,torch.zeros(core.life.n_input))
                    if core.chemistry.tick!=core.moe_cortex.global_clock_tick:
                        raise ValueError("Clock mismatch")
                    if len(core.life.replay)<before:
                        break
            m.report("sleep",phase=core.chemistry.phase,replayed=before-len(core.life.replay),ticks=j+1)


if __name__=="__main__":
    main()
