"""Wave40c: no dedicated calibration, all required sessions charged.

Compare static exact modes, cold Wave38 and a continuing Wave40c lineage.
Independent graph ID is provenance only; native frame/trace guards remain.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import tempfile
from time import perf_counter_ns

from neuroenergetic_arbitration import Config, MODES, context_of
from neuroenergetic_meta_memory import Domain
from neuroenergetic_consolidation import ConsolidationBook, ConsolidationPolicy, load_book

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Config()
POLICY = ConsolidationPolicy()


def pure():
    domain = Domain("reference", "injected", "abstract", "1", "selected")
    c = [context_of(32, 2, 3, 64, d, r, g)
         for d, r, g in ((.8, .7, .8), (.15, .9, .3), (0., .9, .8))]
    good = dict(always=2200, periodic=850, reserved=2600, full=3100)
    bad = dict(always=1200, periodic=2100, reserved=1600, full=2300)
    rng = random.Random(40)
    data = None
    rows = []
    for stage, context in enumerate((c[0], c[1], c[2], c[2])):
        now = 10**12+stage*10**6
        if data is None:
            b = ConsolidationBook(domain, CONFIG, POLICY)
        else:
            b, reason = load_book(data, domain, CONFIG, POLICY, now_ns=now)
            assert reason == "loaded"
        a = b.start(hashlib.sha256(str(stage).encode()).hexdigest(), now_ns=now)
        table = bad if stage == 3 else good
        costs = dict(always=0, selected=0)
        for _ in range(18):
            d = a.choose(context, 64)
            noise = rng.uniform(.98, 1.02)
            # Only selected elapsed cost goes to the controller.
            actual = round(table[d.mode]*64*noise)
            a.observe(d, actual)
            costs["selected"] += actual
            costs["always"] += round(table["always"]*64*noise)
        a.finish()
        data = b.dump()
        rows.append(dict(stage=stage, costs=costs, reasons=dict(Counter(h["reason"] for h in a.history)),
                         events=a.events, discovery=b.exploration, validations=b.validations,
                         evidence=len(b.records), bank_bytes=len(data)))
    assert rows[2]["reasons"].get("consolidation_probe_hierarchy") == 2
    assert any(e["reason"] == "probe_rejected" for e in rows[3]["events"])
    assert "consolidation_lease" not in rows[3]["reasons"]
    return dict(scope="injected selected costs; not native time", sessions=rows,
                total={k: sum(r["costs"][k] for r in rows) for k in ("always", "selected")})


def native():
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    from dual_time import Epoch
    from native_dual_time import HeldInput
    from native_arbitration import run_schedule
    from native_meta_memory import graph_digest
    from native_consolidation import consolidation_domain

    torch.set_num_threads(1)
    domain = consolidation_domain()
    modes = (*MODES, "cold", "consolidated")
    repetitions = 3

    def fixture(seed, n, stage):
        rng = np.random.default_rng(seed)
        initial = CorticalSynapticMesh(2, n, seed=seed, connections_per_source=3)
        initial.population_state = torch.tensor(rng.uniform(0, 2, (1, n)), dtype=torch.float32)
        initial.eligibility.copy_(torch.tensor(rng.uniform(0, 8, initial.eligibility.shape), dtype=torch.float32))
        initial.recurrent_eligibility.copy_(torch.tensor(rng.uniform(0, 8, initial.recurrent_eligibility.shape),
                                                        dtype=torch.float32))
        profiles = ["dense", "mixed", "quiet"]*12
        if stage == 1:
            profiles = (["dense"]*4+["mixed"]*4+["novel_quiet"]*4)*3
        elif stage == 2:
            profiles = ["dense", "novel_mixed", "quiet"]*12
            rng.shuffle(profiles)
        schedule = []
        for i, p in enumerate(profiles):
            if p == "dense":
                spikes = rng.uniform(.8, 1, (2, 1, n))
                chemistry, ach, release = [[1., 0., 0.], [.9, .05, 0.]], .5, 2.
            elif p in ("mixed", "novel_mixed"):
                spikes = np.zeros(2*n)
                idx = rng.choice(2*n, size=max(1, int(.15*2*n)), replace=False)
                spikes[idx] = rng.uniform(.1, 1, len(idx))
                spikes = spikes.reshape(2, 1, n)
                chemistry, ach, release = ([[.4, .15, 0.], [.5, .2, 0.]], 2., 1.) if p == "mixed" else (
                    [[.85, .05, 0.], [.9, 0., 0.]], .5, 1.)
            else:
                spikes = np.zeros((2, 1, n))
                chemistry, ach, release = ([[.85, .05, 0.], [.9, 0., 0.]], 2., 1.) if p == "quiet" else (
                    [[.4, .15, 0.], [.5, .2, 0.]], .5, 1.)
            schedule.append(HeldInput(Epoch(i*64, (i+1)*64), torch.tensor(spikes, dtype=torch.float32),
                                      torch.tensor([.55, .45]), torch.tensor(chemistry), ach, release))
        return initial, schedule

    def equal(x, y):
        return torch.equal(x.view(torch.int32), y.view(torch.int32)) if x.dtype == torch.float32 else torch.equal(x, y)

    def owner_parity(a, b):
        for name in ("population_state", "eligibility", "recurrent_eligibility", "zone_targets",
                     "zone_connection_weights", "recurrent_targets", "recurrent_connection_weights"):
            assert equal(getattr(a, name), getattr(b, name)), name
        for name in ("last_tick_id", "total_steps", "total_updates", "last_update_norm", "last_telemetry"):
            assert getattr(a, name) == getattr(b, name), name

    def frame_parity(a, b):
        assert len(a.frames) == len(b.frames)
        for x, y in zip(a.frames, b.frames):
            for name in ("activity", "winner_zone", "final_source", "local_chemical_gain",
                         "ne_surprise_gain_by_zone", "zonal_eligibility", "recurrent_eligibility"):
                assert equal(getattr(x, name), getattr(y, name)), (x.tick_id, name)
            for name in ("tick_id", "global_release_gain", "recurrent_retention", "telemetry"):
                assert getattr(x, name) == getattr(y, name), (x.tick_id, name)
        owner_parity(a.owner, b.owner)

    rows = []
    with tempfile.TemporaryDirectory(prefix="zano-consolidation-") as directory:
        for n, seeds in ((32, (557, 563, 569)), (128, (571, 577, 587))):
            bank_path = Path(directory)/f"lineage-{n}.json"
            sessions = []
            seen = set()
            for stage, seed in enumerate(seeds):
                initial, schedule = fixture(seed, n, stage)
                untouched, _ = fixture(seed, n, stage)
                graph = graph_digest(initial)
                assert graph not in seen
                seen.add(graph)
                times = {m: [] for m in modes}
                repeats = []
                first_payload = None
                for rep in range(repetitions):
                    rotation = (rep*2+stage) % len(modes)
                    order = modes[rotation:]+modes[:rotation]
                    result = {}
                    for m in order:
                        start = perf_counter_ns()
                        if m == "consolidated":
                            measured_domain = consolidation_domain()
                            if stage:
                                b, loaded = load_book(bank_path.read_bytes(), measured_domain, CONFIG, POLICY)
                                assert loaded in ("loaded", "no_fresh_evidence")
                            else:
                                b, loaded = ConsolidationBook(measured_domain, CONFIG, POLICY), "new"
                            controller = b.start(graph_digest(initial))
                            ex0, val0 = b.exploration, b.validations
                            out = run_schedule(initial, schedule, mode="adaptive", controller=controller)
                            controller.finish()
                            payload = b.dump()
                            # Charge import, runtime signature, bookkeeping,
                            # graph digest and actual serialized file write.
                            candidate_path = Path(directory)/f"candidate-{n}-{stage}-{rep}.json"
                            candidate_path.write_bytes(payload)
                            if rep == 0:
                                first_payload = payload
                        else:
                            out = run_schedule(initial, schedule, mode="adaptive" if m == "cold" else m)
                        times[m].append((perf_counter_ns()-start)/1e9)
                        result[m] = out
                    for m in modes:
                        owner_parity(result["full"].owner, result[m].owner)
                    owner_parity(initial, untouched)
                    a = result["consolidated"]
                    assert sum(e["exploratory"] for e in a.epoch_receipts) == b.exploration-ex0 == a.exploration
                    assert sum(e["reason"] in ("consolidation_probe_exact", "consolidation_probe_hierarchy")
                               for e in a.epoch_receipts) == b.validations-val0
                    assert b.exploration <= CONFIG.global_exploration and b.validations <= POLICY.max_validations
                    replay_ticks = 0
                    if rep == 0:
                        full = run_schedule(initial, schedule, mode="full", capture=True)
                        for m in ("cold", "consolidated"):
                            choices = tuple(e["mode"] for e in result[m].epoch_receipts)
                            recorded = run_schedule(initial, schedule, mode="recorded", recorded=choices, capture=True)
                            frame_parity(full, recorded)
                        replay_ticks = len(full.frames)
                    repeats.append(dict(rep=rep, load_reason=loaded, new_discovery=b.exploration-ex0,
                                        new_validation=b.validations-val0, lifetime_discovery=b.exploration,
                                        lifetime_validation=b.validations, evidence_records=len(b.records),
                                        bank_bytes=len(payload), selector_ns=a.selector_ns,
                                        modes=dict(Counter(e["mode"] for e in a.epoch_receipts)),
                                        reasons=dict(Counter(e["reason"] for e in a.epoch_receipts)),
                                        events=a.controller.events, decisions=a.epoch_receipts,
                                        native_calls=a.native_calls, trace_only_ticks=a.trace_only_ticks,
                                        cold_exploration=result["cold"].exploration,
                                        frame_parity_ticks=replay_ticks))
                assert first_payload is not None
                # Promote only the first actual repetition (no timing oracle).
                # File write measured above; this rename does not rewrite it.
                first_path = Path(directory)/f"candidate-{n}-{stage}-0.json"
                first_path.replace(bank_path)
                assert bank_path.read_bytes() == first_payload
                med = {m: statistics.median(times[m]) for m in modes}
                sessions.append(dict(stage=stage, seed=seed, graph=graph, raw_seconds=times, median_seconds=med,
                                     first_bank_sha256=hashlib.sha256(first_payload).hexdigest(),
                                     first_bank=json.loads(first_payload), reps=repeats,
                                     frame_parity_ticks=sum(r["frame_parity_ticks"] for r in repeats),
                                     endpoint_parity_runs=repetitions))
            aggregate = {m: sum(r["median_seconds"][m] for r in sessions) for m in modes}
            rows.append(dict(width=n, sessions=sessions, aggregate_seconds=aggregate,
                             best_static=min(MODES, key=lambda m: aggregate[m]),
                             no_dedicated_calibration=True))
        _, rejected = load_book(first_payload, domain, CONFIG,
                                ConsolidationPolicy(lease_visits=30))
        assert rejected == "policy_mismatch"
    return dict(domain=domain.__dict__, policy=POLICY.__dict__, workloads=rows,
                frame_parity_ticks=sum(s["frame_parity_ticks"] for w in rows for s in w["sessions"]),
                endpoint_parity_runs=sum(s["endpoint_parity_runs"] for w in rows for s in w["sessions"]),
                policy_mismatch_rejected=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    report = dict(scope="isolated native CPU selected wall cost, not training, speech or physical energy",
                  pure=pure())
    if not args.reference_only:
        report["native"] = native()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
