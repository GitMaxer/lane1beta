"""Input-only test on disposable Flat instances. No training or native ticks."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..global_merge.experience_core import Experience, ExperienceCore
from ..hmce.vsa2_projector.experience import DiscoveryPolicy
from ..hmce.vsa2_projector.resonant_binding import metabolism_from_arrays
from ..hmce.vsa2_projector.role_order_bpe import ACTIVE, ASSETS, KNOWN, NAMES, UNKNOWN
from ..hmce.vsa2_projector.semantic_atlas import Policy
from .attention import Reader, Sensor
from .body import KnowledgeBody
from .bound_world import ROLES
from .contract import LABELS, SPATIAL_EVENT, require
from .relation_example import event

SEEDS = (12101, 12109, 12113)
# Lab addresses for the six upper triangle edges of four observed positions.
# The HMCE labels are not interpreted as evidence of grammatical agency.
SENSOR = Sensor("flat-mention-edges-v1", tuple((i, (i,)) for i in range(6)))
PLACE = ("attention-lab", SENSOR.name, 0)
CLASSES = ("alpha", "beta", "gamma")
POLICY = Policy(
    min_fit=6,
    min_cal=4,
    min_negative=6,
    coverage=0.8,
    false_accept=0.0,
    covariance_ridge=16.0,
    radius_factors=(1.0, 1.5, 2.0, 3.0, 5.0),
)


def numeric(t):
    return t.detach().contiguous().cpu().double().numpy().copy()


def features(core, text, atoms):
    ids = core.encode_text(text)
    # The fixture supplies the four mention boundaries. Detect unexpected
    # segmentation before taking any measurements. No IDs reach the reader.
    mentions = [core.encode_text(s)[0] for s in atoms]
    require([i for i in ids if i in mentions] == mentions, "mention segmentation")
    v = np.stack([numeric(core.get_vec64(i)) for i in mentions])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cos = (v @ v.T)[np.triu_indices(4, 1)]
    # Numeric repeat detector. Between the two cutoffs retain the mixture.
    edge = np.clip((cos - 0.5) / 0.4, 0.0, 1.0)
    stock = numeric(core.compute_stimulus_vec64(ids)).reshape(64)
    return tuple(map(float, np.r_[edge, 0.10 * stock[6:]])), stock


def corpus(core, seed):
    pool = [s for s in dict.fromkeys(NAMES.split()) if len(core.encode_text(s)) == 1]
    require(len(pool) >= 288, "single-token fixture")
    names = np.random.default_rng(seed + 41001).permutation(pool)[:288].reshape(72, 4)
    require(
        len({core.encode_text(s)[0] for s in names.ravel()}) == 288, "token overlap"
    )
    batches = [[], [], [], []]
    digest = sha256()
    for i, group in enumerate(names):
        part = 0 if i < 24 else 1 if i < 42 else 2 if i < 48 else 3
        split = ("fit", "cal", "cal", "test")[part]
        template = ACTIVE[split][i % len(ACTIVE[split])]
        for j in range(6) if part == 3 else [i % 3 + (3 if part == 2 else 0)]:
            atoms = tuple(group[k] for k in (KNOWN + UNKNOWN)[j])
            text = template.format(*atoms)
            point, stock = features(core, text, atoms)
            sha = sha256(text.encode()).hexdigest()
            digest.update(bytes.fromhex(sha))
            digest.update(np.asarray(point, dtype="<f8").tobytes())
            batches[part].append((i, sha, point, stock, CLASSES[j] if j < 3 else None))
    return batches, digest.hexdigest()


def acquire(batches):
    body = KnowledgeBody("mention-lab", [*CLASSES, "route", "sensor"], {"sense": ROLES})
    owner = ExperienceCore(body, "mention-input", scope=PLACE[0], policy=POLICY)
    parts = []
    for part, batch in enumerate(batches[:3]):
        rows = []
        for i, sha, point, _, label in batch:
            # Only fit groups provide the external association edge -> name.
            who = label if part == 0 else "route"
            fields = SENSOR.full(point).rows if part == 0 else ()
            packet = event(
                "association-" + who if part == 0 else "input-" + sha,
                f"source-{i}",
                who,
                "sense",
                "sensor",
                source="text-" + sha,
                scope=PLACE[0],
                context=PLACE[1],
                time=PLACE[2],
                partition="fit",
                version=SPATIAL_EVENT,
                before={},
                before_levels={},
                after={LABELS[k]: list(p) for k, _, p in fields},
                after_levels={LABELS[k]: l for k, l, _ in fields},
            )
            rows.append(Experience(packet, SENSOR.name, point))
        parts.append(tuple(rows))
    publication = owner.acquire(
        PLACE[1],
        SENSOR.name,
        *parts,
        policy=DiscoveryPolicy(neighbors=3),
        expected_digest=owner.digest(),
    )
    return owner, publication


def outcome(label, pred):
    if label is None:
        return "unknown_refused" if pred is None else "unknown_admitted"
    if pred is None:
        return "known_refused"
    return "correct" if label == pred else "wrong"


def controls(owner, batches):
    catalog, _ = owner.views()
    votes = defaultdict(set)

    def chart(point):
        route = catalog.route(point, PLACE[1])
        return route.candidates[0].chart if route.status == "routed" else None

    for _, _, x, _, label in batches[0]:
        key = chart(x)
        if key is not None:
            votes[key].add(label)
    learned = {k: next(iter(v)) for k, v in votes.items() if len(v) == 1}
    totals = defaultdict(Counter)
    for _, _, x, raw, label in batches[3]:
        totals["chart_only"][outcome(label, learned.get(chart(x)))] += 1
        for arm, feature, col in (
            ("typed_nearest", x[:6], 2),
            ("stock_nearest", raw, 3),
        ):
            # Forced nearest neighbour. No negative threshold.
            near = min(
                batches[0],
                key=lambda r, feature=feature, col=col: np.linalg.norm(
                    np.asarray(r[col][: len(feature)]) - feature
                ),
            )
            totals[arm][outcome(label, near[-1])] += 1
    return dict(totals)


def evaluate(owner, batch, seed, state, *, limit=512, order="adaptive", check=False):
    reader = Reader(owner, SENSOR, PLACE, "sense", *ROLES, seed=seed, max_width=limit)
    decisions = []
    timings = []
    oracle_ms = []
    routed_ms = []
    tags = Counter()
    measured = Counter()
    matches = swaps = 0
    for j, (_, sha, point, _, label) in enumerate(batch):
        start = perf_counter()
        observation = reader.capture(point, sha)
        decision = reader.read(
            observation, state, expected_pin=observation.pin, order=order
        )
        timings.append(1000 * (perf_counter() - start))
        tags[
            outcome(
                label, None if decision.candidate is None else decision.candidate[5]
            )
        ] += 1
        measured[len(decision.measured)] += 1
        decisions.append(decision)
        if decision.decoded_pages:
            routed_ms.append(timings[-1])
        if check:
            start = perf_counter()
            oracle = owner.search(
                PLACE,
                "sense",
                *ROLES,
                SENSOR.full(point),
                point,
                seed=seed,
                width=decision.width,
                top_k=1,
            )
            if decision.decoded_pages:
                oracle_ms.append(1000 * (perf_counter() - start))
            key = None if oracle.search is None else oracle.search.candidate
            require(
                (oracle.status, key) == (decision.status, decision.candidate),
                "full disagreement",
            )
            if key is not None:
                require(oracle.search.hits[0].proof == decision.proof, "source proof")
            matches += 1
            other = batch[(j + 1) % len(batch)][2]
            # Swap a single informative or residual coordinate after ingress.
            pos = next(i for i in range(64) if point[i] != other[i])
            changed = list(point)
            changed[pos] = other[pos]
            denied = reader.read(
                replace(observation, point=tuple(changed)),
                state,
                expected_pin=observation.pin,
            )
            require(
                denied.status == "observation_mismatch" and denied.decoded_pages == 0,
                "swap accepted",
            )
            swaps += 1
    return {
        "atp_reserve": state.atp_reserve,
        "ado_burden": state.ado_burden,
        "ceiling": state.ceiling(),
        "width": decisions[0].width,
        "budget": decisions[0].budget,
        "outcomes": dict(tags),
        "steps": dict(measured),
        "exact_checks": matches,
        "rejected_swaps": swaps,
        "pages": sum(d.decoded_pages for d in decisions),
        "early": sum(d.early for d in decisions),
        "statuses": dict(Counter(d.status for d in decisions)),
        "routed_ms_p50": float(np.median(routed_ms)) if routed_ms else None,
        "routed_full_ms_p50": float(np.median(oracle_ms)) if oracle_ms else None,
        "ms_p50": float(np.median(timings)),
    }, decisions


def experiment(core, seed, torch):
    from ziwago.organism.trainer_handoff import data_sha256

    chem = core.chemistry

    def clock():
        return int(chem.tick), int(core.moe_cortex.global_clock_tick)

    def pin():
        return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))

    def encoder():
        v = core.vsa_encoder
        digest = sha256()
        for value in (v.hashed_sdr.micro_weights, v.w_proj, v.base_active_bins):
            digest.update(numeric(value).tobytes())
        return digest.hexdigest(), int(v.hashed_sdr.learn_updates)

    start = clock()
    enc = encoder()
    batches, input_sha = corpus(core, seed)
    owner, pub = acquire(batches)
    base = owner.digest()
    stats = controls(owner, batches)
    original = pin()
    a0, d0 = chem.zone_atp.clone(), chem.zone_ado.clone()

    def state():
        return metabolism_from_arrays(
            numeric(chem.zone_atp), numeric(chem.zone_ado), numeric(a0), numeric(d0)
        )

    def run(**opts):
        return evaluate(owner, batches[3], seed, state(), **opts)

    arms = {}
    arms["high"], high = run(check=True)
    arms["variance"], _ = run(order="variance", check=True)
    arms["fixed"], fixed = run(order="fixed", check=True)
    arms["high256"], high256 = run(limit=256, check=True)
    require(
        [(r.status, r.candidate) for r in fixed]
        == [(r.status, r.candidate) for r in high],
        "order disagreement",
    )
    try:
        with torch.no_grad():
            chem.zone_atp.mul_(0.5)
        arms["low_atp"], low = run()
        with torch.no_grad():
            chem.zone_atp.copy_(a0)
            chem.zone_ado.add_(0.5)
        arms["high_ado"], ado = run()
        require(low == ado, "policy-equivalent signals disagree")
        with torch.no_grad():
            chem.zone_ado.copy_(d0)
            chem.zone_atp.mul_(0.1)
        arms["depleted"], empty = run()
        require(
            all(
                r.status == "deferred" and not r.measured and not r.decoded_pages
                for r in empty
            ),
            "depleted budget violation",
        )
    finally:
        with torch.no_grad():
            chem.zone_atp.copy_(a0)
            chem.zone_ado.copy_(d0)
    _, restored = run()
    require(
        restored == high
        and start == clock()
        and encoder() == enc
        and pin() == original
        and owner.digest() == base,
        "read mutated state or intervention failed rollback",
    )
    require(
        all(
            a.status == "deferred" or (a.status, a.candidate) == (b.status, b.candidate)
            for a, b in zip(low, high256, strict=True)
        ),
        "unsafe metabolic shortcut",
    )
    return {
        "seed": seed,
        "points_sha": input_sha,
        "runtime_sha": original,
        "encoder_sha": enc[0],
        "learn_updates": enc[1],
        "owner_sha": base,
        "clock": start,
        "rollback_exact": True,
        "charts": len(owner.views()[0].active()),
        "acquired": pub["status"],
        "controls": stats,
        "arms": arms,
        "depth_changes_256": sum(
            len(a.measured) != len(b.measured)
            for a, b in zip(low, high256, strict=True)
        ),
    }


def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    for seed in args.seeds:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data" / "gpt2"
            folder.mkdir(parents=True)
            for name, digest in ASSETS.items():
                raw = (args.assets / "data" / "gpt2" / name).read_bytes()
                require(sha256(raw).hexdigest() == digest, "BPE pin")
                (folder / name).write_bytes(raw)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            core = Flat(
                root,
                workers=1,
                cpu_threads=1,
                seed=seed,
                cortical_shape=(2, 128),
                speech_representation="coincidence",
                collect_telemetry=False,
            )
            try:
                result = experiment(core, seed, torch)
            finally:
                core.close()
            results.append(result)
            print(
                seed, result["charts"], result["arms"]["high"]["outcomes"], flush=True
            )
    args.out.write_text(
        json.dumps(
            {
                "assets": ASSETS,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "native_activation": False,
                "runs": results,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
