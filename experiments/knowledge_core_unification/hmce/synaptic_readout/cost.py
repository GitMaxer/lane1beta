"""One-thread CPU microbenchmarks. Duration is descriptive, outside exact replay."""

import json
from statistics import median
from time import process_time_ns

import numpy as np
import torch

from ...hkb.body import KnowledgeBody
from ...hkb.bound_world import HOME, ROLES, record
from ...hkb.superposition import Memory
from .bridge import FrozenProjection, ReadMap, chart
from .hkb_probe import SEEDS, check_source, fixture, state
from .packet import Packet, pack, read_packet
from .weights_probe import PARENTS, physiology, route


def microseconds(f, n=1, repeats=9):
    f()
    samples = []
    for _ in range(repeats):
        start = process_time_ns()
        f()
        samples.append((process_time_ns() - start) / n / 1000)
    return round(median(samples), 3)


@torch.no_grad()
def main():
    check_source()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    seed = SEEDS[0]
    q, keys, z, facets, sensory, ids, a, _, _ = fixture(seed)
    roles = chart(seed + 211)
    syn = FrozenProjection(roles, sensory)
    subjects = [f"source-{i}" for i in range(PARENTS)]
    body = KnowledgeBody("hmce-probe", [*subjects, "sensor"], {"sense": ROLES})
    addresses = [(*HOME, "sense", "agent", who, "patient") for who in subjects]
    for i, who in enumerate(subjects):
        record(body, "obs-" + who, who, state(ids, a, i))
    n = len(q)
    single = pack(q, keys, policy="relative")
    if set(single.counts) != {1}:
        raise AssertionError("single-address timing requires exactly one slot")
    # Same batch size. Build explicit same-facet pairs, independently of
    # their values, to measure the cost of a second address after routing.
    pairs = []
    for f in np.unique(facets):
        slots = np.flatnonzero(facets.ravel() == f)
        if len(slots) > 1:
            pairs.extend(zip(slots, np.roll(slots, 1), strict=True))
    slots = np.array([pairs[i % len(pairs)] for i in range(n)], dtype=np.uint8)
    double = Packet(bytes([2]) * n, slots.tobytes())
    result = {
        "seed": seed,
        "batch": n,
        "repeats": 9,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "bytes": {
            "keys": keys.nbytes,
            "role_frame": roles.nbytes,
            "signed_weights": sum(s.w.nbytes for s in syn.synapses),
            "dense_addresses": z.nbytes,
            "single_addresses": single.nbytes,
            "double_addresses": double.nbytes,
        },
        "cpu_us_per_query": {
            "dense_route": microseconds(lambda: route(q, keys, qualify_each=True), n),
            "threshold_route": microseconds(lambda: pack(q, keys), n),
            "relative_route": microseconds(lambda: pack(q, keys, policy="relative"), n),
        },
    }
    for width in (256, 512):
        mem = Memory.acquire(body, ("sense",), width=width)
        plan = ReadMap(mem, addresses, facets, roles)
        signal = plan.read(z).signal
        drive = syn.current(signal)
        torch.testing.assert_close(read_packet(single, plan, syn), drive)
        result[str(width)] = {
            "hkb": mem.allocation(),
            "dual_bytes": sum(entry[1].nbytes for entry in plan.plan.values()),
            "cpu_us_build_plan": microseconds(
                lambda mem=mem: ReadMap(mem, addresses, facets, roles)
            ),
            "cpu_us_per_query": {
                "dense_read_and_project": microseconds(
                    lambda plan=plan: syn.current(plan.read(z).signal), n
                ),
                "single_read_and_project": microseconds(
                    lambda plan=plan: read_packet(single, plan, syn), n
                ),
                "double_read_and_project": microseconds(
                    lambda plan=plan: read_packet(double, plan, syn), n
                ),
                "projection_only": microseconds(
                    lambda signal=signal: syn.current(signal), n
                ),
            },
        }
        if width == 256:
            result["cpu_us_per_query"]["physiology_16_ticks"] = microseconds(
                lambda drive=drive: physiology(drive, seed, 4, 1.6), n
            )
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
