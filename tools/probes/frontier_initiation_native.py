"""03.3.4. Isolated native first-step vs persistent interventions, full vocabulary."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from tools.probes.frontier_bidirectional_native import PIN
from tools.probes.frontier_bidirectional_panel import WORDS, lexical
from tools.probes.frontier_geometry_native import (
    ExternalEvaluationBackupCache, Flat, case, hook, pair, require, train_wave, vector)
from tools.probes.frontier_initiation import ARMS, CONTROL_ARMS, plan
from tools.probes.frontier_initiation_panel import SEEDS, cohort, lessons, lexicon, probes
from tools.probes.native_full_vocab_retention import (
    LOCAL_ASSET_SHA, check_vocab, data_sha256, digest, observe_rank, source_identity,
    verify_recovered_rollout, verify_source_identity)


def emit(stage, **fields):
    print("FRONTIER0334 "+json.dumps(dict(stage=stage, **fields), sort_keys=True,
                                     allow_nan=False, separators=(",", ":")), flush=True)


@torch.no_grad()
def measure(core, ids, cache, labels, t, arm):
    # The observer needs a singleton diagnostic reference. Drop dummy ranks.
    ref = case(core, t.key, t.prompt, t.answer[0] if t.answer else WORDS[0])
    pool, dist = core._decoder_query, core._language_token_distribution
    rec, seen = {}, []
    loop = core.spiking_language_loop
    origin, tick = digest(core), int(core.chemistry.tick)
    projector = data_sha256(loop.w_projector)

    def encode(text):
        return tuple(vector(core.get_vec64(i)) for i in core.encode_text(text))

    def aggregate(q, poles):
        require(not rec, "duplicate query")
        base = pool(q, poles)
        before = int(core.chemistry.tick)
        z = plan(vector(base), t.prompt, arm, encode)
        rec.update(plan=z, base=vector(base),
                   upstream=data_sha256([vector(q), list(map(vector, poles)), vector(base)]),
                   ca3=list(core.last_selected_ca3_pole_indices))
        require(before == int(core.chemistry.tick), "query advanced clock")
        return base

    def distribution(q_vec, prefix, pos, *args, **kw):
        require(pos == len(seen) and vector(q_vec) == rec["base"], "unpaired distribution input")
        z = rec["plan"]
        v = z.first if pos == 0 else z.later
        query = q_vec.new_tensor(v) if v != rec["base"] else q_vec
        require(math.isclose(float(q_vec.norm()), float(query.norm()), rel_tol=1e-6,
                             abs_tol=1e-8), "query magnitude changed")
        tokens, logits, out, l5 = dist(query, prefix, pos, *args, **kw)
        require(tokens == ids and data_sha256(loop.w_projector) == projector, "vocab/projector")
        event = bool(loop.last_spike_nonzero)
        if event:
            read = loop.decoder_input(loop.last_features)
            require(torch.allclose(read.to(loop.w_projector) @ loop.w_projector, logits,
                                   atol=2e-6, rtol=2e-6), "physical read disagrees")
        info = dict(query=data_sha256(vector(query)), gap=None, target_eos=None)
        if pos == 0 and event and t.answer:
            a = float(logits[labels[t.answer[0]]])
            info["target_eos"] = a-float(logits[core.eos_token_id])
            if t.foil:
                info["gap"] = a-float(logits[labels[t.foil]])
        seen.append(info)
        return tokens, logits, out, l5

    with core.evaluation_context(external_backup_cache=cache):
        with ExitStack() as stack:
            stack.enter_context(hook(core, "_decoder_query", aggregate))
            stack.enter_context(hook(core, "_language_token_distribution", distribution))
            ranks, receipts = stack.enter_context(observe_rank(core, ref, ids, 1))
            gen = core.pure_neural_generate_response(t.prompt, max_tokens=3, use_ngrams=False,
                beam_width=1, branch_factor=1, mesh_recovery_extra_windows=1,
                release_adaptation=True, query_preparation_mode="native")
        end = int(core.chemistry.tick)
        checked = verify_recovered_rollout(core, ref, gen, receipts, start_tick=tick, end_tick=end,
                                            max_tokens=3, recovery=1, release=True)
        require(len(receipts) == len(seen) == len(ranks) and gen["query_preparation_mode"] == "native",
                "incomplete observation")
        actual = list(gen["selected_decoder_decision_token_ids"])
        steps = []
        for r, m, s in zip(receipts, ranks, seen, strict=True):
            raw = r["raw_eos"]
            steps.append(dict(event=r["eventful"], winner=raw["winner_token_id"],
                              eos=raw["eos_margin"], eos_rank=raw["eos_rank"], query=s["query"],
                              feature=m["feature_sha256"], frames=r["physical_frame_ticks"],
                              recovery=len(r["windows"])-1))
        z = rec["plan"]
        scored = bool(t.answer and steps[0]["event"])
        first = ranks[0]
        goal = [labels[w] for w in t.answer]+[core.eos_token_id]
        row = dict(key=t.key, task=t.task, prompt=t.prompt, arm=arm,
                   route=z.route, cosine=z.cosine, common=z.common, ca3=rec["ca3"],
                   upstream=rec["upstream"], steps=steps, ticks=end-tick, ids=actual,
                   output=core.decode_tokens(actual), finish=gen["generation_finish_reason"],
                   receipt=checked["observed_receipt_sha256"],
                   exact=None if t.task == "fallback" else actual == goal and gen["eos_selected"],
                   rank=first["rank"] if scored else None,
                   worst=first["worst_rank"] if scored else None,
                   margin=first["margin"] if scored else None,
                   target_eos=seen[0]["target_eos"], gap=seen[0]["gap"])
    require(digest(core) == origin and int(core.chemistry.tick) == tick, "evaluation drift")
    return row


def run(root, seed):
    for name, expected in LOCAL_ASSET_SHA.items():
        p = root/"data"/"gpt2"/name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == expected, "BPE asset")
    identity = source_identity()
    require(bool(identity["source_checkout_sha"]) and identity["source_checkout_tracked_dirty"] is False,
            "dirty source")
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    emit("start", seed=seed, cohort=cohort(seed), pin=PIN, source=identity, arms=ARMS,
         vocab=50257, shape=[4, 256])
    core = Flat(root=root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(4, 256),
                speech_representation="coincidence", collect_telemetry=False)
    try:
        ids = list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core, ids)
        tests = {(w, i): case(core, f"lex.{w}.{i}", lexical(w, i), w,
                               "train" if i < 2 else "heldout")
                 for w in WORDS for i in range(3)}
        labels = {w: tests[w, 0].target for w in WORDS}
        require(len(set(labels.values())) == len(WORDS) and core.eos_token_id == 50256, "labels")
        emit("labels", mapping=labels)
        trials, lex = list(probes(seed)), list(lexicon(seed))
        require(len({tuple(core.encode_text(t.prompt)) for t in trials}) == len(trials), "duplicate")
        for wave in range(1, 4):
            seq = [pair(core, tests[w, v]) for w, v in lessons(seed, wave)]
            tick = int(core.chemistry.tick)
            r = train_wave(core, seq, wave)
            emit("train", wave=wave, presentations=len(seq), ticks=int(core.chemistry.tick)-tick,
                 mesh=r["spiking_token_updates"], dendritic=r["readout_token_updates"])
        owner = digest(core)
        emit("trained", owner=owner)
        upstream, firsts, lexical_rows = {}, {}, {}
        total = 0
        for arm in ("before", *ARMS, "after"):
            is_lex = arm in ("before", "after")
            mode = {"before": "stock", "after": "start"}.get(arm, arm)
            active = lex if is_lex else [t for t in trials if t.task == "relation" or arm in CONTROL_ARMS]
            with ExternalEvaluationBackupCache() as cache:
                for i, t in enumerate(active):
                    row = measure(core, ids, cache, labels, t, mode)
                    up = (row["upstream"], row["ca3"])
                    require(upstream.setdefault(t.key, up) == up, "upstream mismatch")
                    if is_lex:
                        obs = {k: v for k, v in row.items() if k not in ("arm", "route")}
                        require(lexical_rows.setdefault(t.key, obs) == obs, "lexical drift")
                    if not is_lex and arm in ("start", "sustain"):
                        require(firsts.setdefault(t.key, row["steps"][0]) == row["steps"][0],
                                "timing contrast differs on first step")
                    emit("response", block=arm, **row)
                    total += 1
                    if i == 0 and not is_lex:
                        require(measure(core, ids, cache, labels, t, mode) == row, "repeat failed")
                        emit("repeat", arm=arm, key=t.key, identical=True)
            require(digest(core) == owner, "owner changed")
        check_vocab(core, ids)
        verify_source_identity(identity, source_identity())
        emit("end", seed=seed, total=total, restored=True, owner=owner, installed=False)
    finally:
        core.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = cli.parse_args()
    run(args.assets, args.seed)
