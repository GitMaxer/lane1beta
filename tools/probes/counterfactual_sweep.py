"""Cross the frozen rumor inventory and certify the bounded-error experiment tree."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import counterfactual_ab as lab, audit_counterfactual as audit
from tools.probes.audit_successor import require
from tools.probes.stream_order import Reader
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language import counterfactual as model
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256


def compile_panel(folder, assets):
    cfg = json.loads((folder/"trace.jsonl").read_bytes().splitlines()[0])
    seed = cfg["seed"]
    for k, v in cfg["assets"].items():
        require(sha256((assets/"data/gpt2"/k).read_bytes()).hexdigest() == v, "Wrong tokenizer")
    paths = [str(assets/"data/gpt2"/name) for name in ("vocab.json", "merges.txt")]
    _init_bpe_worker(*paths)
    for name, value in audit.audit(folder).items():
        require((folder/name).read_bytes() == value.encode(), "Evidence drift")
    reader = Reader(CompositionalVSABPEEncoder(*paths, seed=seed), cfg)
    trials = {t["stage"]: t for t in map(json.loads, (folder/"learning.jsonl").read_bytes().splitlines())}
    _, units, pairs = next(audit.prev.data.corpus(seed))
    fixture = lab.Fixture(reader, units, pairs)
    receipt = Flat.observe_counterfactual_stream(reader, " ".join(units), final=True,
                                                sources=lab.baseline.SOURCES, seed=seed)
    require(receipt["events"] == trials["poison/B"]["events"], "Full text vs chunk drift")
    initial = replace(vars(reader).pop("external_operator_stream"), pending=None)
    keys = initial.space.keys
    require(all(tuple(world[k] for k in keys) == signs
                for world, signs in zip(fixture.worlds, initial.space.pool, strict=True)), "World order")
    return reader, fixture, initial, trials, cfg


def run(reader, state, fixture, story, *, keep=False, silent=False):
    """Reuse just the compiled input and run a fresh, one-reply-at-a-time session."""
    state = replace(state, memory=getattr(reader, "operator_memory", None))
    result = model._advance(reader, state)
    device = lab.Switch(fixture.worlds[fixture.target])
    while q := result["question"]:
        if q["action"] == "report":
            bit = fixture.report(q, story)
        else:
            bit = None if silent else device.execute(q["start"], q["operators"])
        result = Flat.answer_counterfactual(reader, q, q["source"], bit)
    require(not hasattr(reader, "external_operator_stream"), "Unfinished session")
    b, = result["batches"]
    if not keep:
        bank = vars(reader).pop("operator_memory", None)
        if b["deferred"]:
            require(bank is None, "Ambiguous write")
        else:
            weights = {tuple(k): w for k, n, w in bank["rows"] if n == 4}
            require(weights == fixture.worlds[b["winner"]], "Memory drift")
    return b


def tree(state, fixture):
    """Explore both physical outcomes of every informative action.

    Each reachable leaf is independently replayed through the switch for
    every remaining world. A single error is injected only on a trial that
    was actually reached on the corresponding error-free path.
    """
    state = replace(state, sources=(), budget=15, reference=0)
    outcomes = [dict() for _ in fixture.worlds]
    nodes = 0

    def visit(s, path):
        nonlocal nodes
        nodes += 1
        if s.live.bit_count() <= 1 or len(path) == s.budget:
            live = s.live
            while live:
                bit = live & -live
                live ^= bit
                w = bit.bit_length()-1
                device = lab.Switch(fixture.worlds[w])
                errors = [i for i, (start, operators, reply) in enumerate(path, 1)
                          if device.execute(start, operators) != reply]
                require(len(errors) == int(bool(bit & s.spent)), "Physical replay mismatch")
                at = errors[0] if errors else 0
                require(at not in outcomes[w], "Duplicate path")
                outcomes[w][at] = len(path) if s.live == bit else 0
            return
        chosen = model._choose(s)
        require(chosen is not None, "Exhaustion")
        operators = tuple(s.space.keys[i] for i in chosen.indices)
        start = bool(chosen.flip & 1)
        yes = ~chosen.flip if start else chosen.flip
        for reply in (False, True):
            live, spent = model.narrow(s.live, s.spent, yes, reply, True)
            if live:
                visit(replace(s, live=live, spent=spent, history=s.history+(None,)),
                      path+[(start, operators, reply)])

    visit(state, [])
    totals = Counter(nodes=nodes, worlds=len(outcomes))
    rows = []
    for world, history in enumerate(outcomes):
        n = history[0] or state.budget
        require(set(history) == set(range(n+1)), "Missing error placement")
        errors = [history[t] for t in range(1, n+1)]
        totals.update(clean_solved=int(history[0] > 0), clean_by12=int(0 < history[0] <= 12),
                      error_cases=n, error_solved=sum(bool(t) for t in errors),
                      clean_trials=n, all_positions=int(bool(history[0]) and all(errors)))
        rows.append([state.policy, world, history[0], n, sum(bool(t) for t in errors),
                     json.dumps(errors, separators=(",", ":"))])
    return rows, dict(totals)


def retention(reader, state, fixture, trials):
    reader.operator_memory = trials["poison/A"]["memory"]
    result = []
    for step in range(6):
        writes = 0
        if step:
            b = run(reader, state, fixture, 4, keep=True, silent=step == 1)
            writes = len(b["writes"])
        counts = Counter(right=0, wrong=0, unknown=0)
        for key, sign in fixture.worlds[fixture.target].items():
            effects, _ = recognize(reader.operator_memory, list(key))
            counts["unknown" if not effects else "right" if effects[len(key)-1] == sign else "wrong"] += 1
        result.append(dict(step=step, writes=writes, **counts, memory_sha=data_sha256(reader.operator_memory)))
    require(result[0]["memory_sha"] == result[1]["memory_sha"], "Silent experiment changed memory")
    del reader.operator_memory
    return result


def evaluate(folder, assets):
    reader, fixture, active, trials, cfg = compile_panel(folder, assets)
    seed = cfg["seed"]
    random = model._compile(active.space, active.texts, active.sources, active.environment,
                            active.budget, seed, "random", None)
    old = audit.archive(seed)
    require(len(old) == len(fixture.worlds), "Archived world count")
    rows, totals = [], Counter()
    for i, row in enumerate(old):
        target = fixture.worlds[fixture.target]
        distance = sum(target[k] != v for k, v in fixture.worlds[i].items())
        require(int(row["world"]) == i and int(row["distance"]) == distance, "Story mismatch")
        r, b = [run(reader, state, fixture, i) for state in (random, active)]
        require(b["history"][:24] == r["history"][:24], "Unequal speaker panel")
        outcome = [row["B"]]
        costs = []
        for batch in (r, b):
            winner = batch["winner"]
            require(batch["reference"] == i, "Reference mismatch")
            outcome.append("defer" if winner is None else "right" if winner == fixture.target else "wrong")
            actions = batch["history"][24:]
            differences = sum(map(len, batch["conflicts"].values()))
            costs.extend([len(actions), sum(len(a["question"]["operators"]) for a in actions), differences])
            if winner == fixture.target:
                require(differences == 2*distance, "Wrong conflicts")
        if 0 < distance < 12:
            totals.update(["partial", *[a+"_"+v for a, v in zip("ARB", outcome, strict=True)]])
        rows.append([i, distance, *outcome, *costs])
    print(seed, "rumors", dict(totals), flush=True)
    records, proofs = [], {}
    for state in (random, active):
        entries, totals_tree = tree(state, fixture)
        records.extend(entries)
        proofs[state.policy] = totals_tree
        print(seed, state.policy, totals_tree, flush=True)
    table = audit.prev.ep.table
    files = {"rumors.csv": table("story distance A R B R_trials R_commands R_conflicts "
                                  "B_trials B_commands B_conflicts", rows),
             "faults.csv": table("policy world clean_solved_at positions corrected solved_at_by_position", records)}
    summary = dict(seed=seed, truth=fixture.target, partial=dict(totals), trees=proofs,
                   retention=retention(reader, active, fixture, trials),
                   learning_sha256=cfg["learning_sha"], old_worlds_sha256=audit.WORLDS[seed],
                   source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   files={k: sha256(v.encode()).hexdigest() for k, v in files.items()})
    files["sweep.json"] = json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n"
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [audit.REPORT/f"seed{s}" for s in audit.WORLDS]:
        for name, value in evaluate(d, args.assets).items():
            if args.write:
                with (d/name).open("x", encoding="utf-8", newline="") as file:
                    file.write(value)
            else:
                require((d/name).read_bytes() == value.encode(), f"Sweep drift {name}")


if __name__ == "__main__":
    main()
