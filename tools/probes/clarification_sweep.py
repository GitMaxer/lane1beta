"""Exhaustive decision trees on the two frozen sensory inputs. No free decoder."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_active as audit
from tools.probes.stream_order import Reader
from tools.probes.audit_successor import require
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language.clarification import choose, narrow
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256


def check_plan(state, rows, vocab):
    """Match every learner test to outcomes simulated by an independent solver."""
    def check(masks, keys, terms, by_head):
        world = [sum((s > 0) << j for j, s in enumerate(w)) for w in state.space.pool]
        require(len(masks) == 924 and sorted(world) == masks, "Wrong initial worlds")
        options = audit.partitions(rows, masks, terms, by_head, False)
        require(len(options) == len(state.plan.probes) == 78, "Question inventory")
        for (pair, i, j, truth), q in zip(options, state.plan.probes, strict=True):
            yes = sum(1 << t for t, m in enumerate(world) if m in truth)
            require((pair, i, j, yes) == (q.comparison, q.left, q.right, q.yes), "Outcome drift")
        for k, col in enumerate(state.plan.columns):
            require(col == sum(1 << t for t, m in enumerate(world) if m & (1 << k)),
                    "Operator column drift")
        return masks
    audit.prev.solve(rows, vocab, check)


def traverse(plan, policy, budget, draw):
    """Carry the true worlds by error position independently of the learner.

    Each clean path has one child that tells the truth and one that flips
    the current reply. After an error only truthful continuation is legal.
    A world resolved early contributes to every later budget cutoff.
    """
    robust = policy == "robust"
    depth = [Counter() for _ in range(budget+1)]
    faults = defaultdict(Counter)

    def visit(live, spent, actual, turn):
        clean = actual.get(0, 0)
        require(live == sum(actual.values()) and spent == live ^ clean, "Excluded feasible world")
        n, size = clean.bit_count(), live.bit_count()
        known = plan.settled(live)
        done = size == 1
        for t in range(turn, budget+1 if done else turn+1):
            depth[t].update(worlds=n, resolved=n*done, known=n*known,
                            log_pool=n*math.log2(size), cost=n*turn)
        if done or turn == budget:
            for pos, group in actual.items():
                m = group.bit_count()
                if m:
                    faults[pos].update(paths=m, resolved=m*done, cost=m*turn, known=m*known)
                    faults[pos]["max"] = max(faults[pos]["max"], turn)
            return
        selected = choose(plan, live, policy, draw, turn, spent=spent, remaining=budget-turn)
        require(selected, "Search stalled")
        probe, _ = selected
        for same in (True, False):
            matches = probe.yes if same else plan.full ^ probe.yes
            child = {pos: g & matches for pos, g in actual.items() if g & matches}
            if robust and clean & ~matches:
                child[turn+1] = clean & ~matches
            new_live, new_spent = narrow(live, spent, probe.yes, same, robust)
            visit(new_live, new_spent, child, turn+1)

    visit(plan.full, 0, {0: plan.full}, 0)
    require(all(row["worlds"] == 924 for row in depth) and faults[0]["paths"] == 924,
            "Incomplete world coverage")
    if robust:
        require(sum(r["paths"] for k, r in faults.items() if k) == faults[0]["cost"],
                "Missed a possible error position")
    return depth, faults


def retention(reader, units, trials):
    """Keep the same operator memory through unanswered and reversed feedback."""
    history = []
    for stage in ("gain11", "silent", "twin11", "twin11", "twin11"):
        record = trials[stage]["batches"][0]
        row = Flat.observe_active_stream(reader, " ".join(units), final=True, policy="gain",
                                         budget=11, seed=trials[stage]["seed"])
        for turn in record["history"]:
            require(row["question"] == turn["question"], "Prior changed the dialogue")
            row = Flat.answer_clarification(reader, row["question"], turn["same"])
        require(row["question"] is None, "Pending retention question")
        weights = {}
        for expression in audit.prev.data.EXPRESSIONS:
            _, matches = recognize(reader.operator_memory, reader.encode_text(expression))
            weights[expression] = matches[0]["weight"] if matches else 0
        history.append(dict(stage=stage, writes=len(row["batches"][0]["writes"]),
                            memory_sha=data_sha256(reader.operator_memory), weights=weights))
    require(history[0]["memory_sha"] == history[1]["memory_sha"] ==
            trials["gain11"]["memory_sha"], "Retention drift")
    return history


def chart(stats, seed):
    """Fixed ten-turn success vs exact query cost, over all admissible worlds."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="418" viewBox="0 0 960 418">',
           '<title>Восстановление знаков за десять вопросов</title>',
           '<rect width="960" height="418" fill="#f3f6fa" rx="14"/>',
           '<g font-family="DejaVu Sans,sans-serif">']

    def label(x, y, value, size=17, fill="#192d43", weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{fill}" font-weight="{weight}">{value}</text>')

    label(32, 45, "Все 12 знаков за 10 вопросов", 28, weight=700)
    label(32, 77, f"Доля полностью определённых миров  ·  924 варианта  ·  seed {seed}", 18)
    label(922, 115, "Средняя цена¹", 15, anchor="end")
    styles = [("gain11", "Выбор по энтропии", "#02796d"),
              ("random11", "Случайный выбор", "#4564a0"),
              ("direct11", "Только факт", "#636e80")]
    for j, (name, title, color) in enumerate(styles):
        r = stats[name]
        y = 150 + 55*j
        ratio = r["resolved10"]/r["worlds"]
        label(32, y+5, title)
        svg.append(f'<rect x="235" y="{y-11}" width="448" height="22" rx="5" fill="#dfe5ec"/>')
        svg.append(f'<rect x="235" y="{y-11}" width="{448*ratio:.2f}" height="22" rx="5" fill="{color}"/>')
        label(779, y+6, f"{100*ratio:.1f} %".replace(".", ","), 19, color, 700, "end")
        label(920, y+6, f'{r["mean"]:.3f}'.replace(".", ","), 19, anchor="end")
    svg.append('<path d="M32 307 H928" stroke="#bcc8d4"/>')
    label(32, 342, "¹ Среднее число вопросов до решения при честных ответах и лимите 11.", 16)
    label(32, 373, "Для случайного выбора усреднены 17 запусков. В каждом проверены все миры.", 16)
    return "\n".join(svg + ["</g></svg>", ""])


def evaluate(directory, assets):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg = json.loads(raw.splitlines()[0])
    seed = cfg["seed"]
    for k, v in cfg["assets"].items():
        require(sha256((assets/"data/gpt2"/k).read_bytes()).hexdigest() == v, "Wrong BPE files")
    paths = [str(assets/"data/gpt2"/name) for name in ("vocab.json", "merges.txt")]
    _init_bpe_worker(*paths)
    encoder = CompositionalVSABPEEncoder(*paths, seed=seed)
    for name, value in audit.audit(directory).items():
        require((directory/name).read_bytes() == value.encode(), "Native evidence drift")
    trials = {t["stage"]: t for t in map(json.loads, (directory/"learning.jsonl").read_bytes().splitlines())}
    units = trials["passive"]["units"]
    reader = Reader(encoder, cfg)
    receipt = Flat.observe_active_stream(reader, " ".join(units), final=True)
    require(receipt["events"] == trials["passive"]["events"], "Full text vs chunk drift")
    state = reader.external_operator_stream
    rows = {r["at"]: r for r in receipt["events"] if r["status"] == "stored"}
    check_plan(state, rows, audit.prev.vocabulary(seed))
    plan = state.plan
    retention_log = retention(Reader(encoder, cfg), units, trials)
    stats, costs, errors = {}, [], []
    for policy, budget in (("gain", 11), ("direct", 11), ("random", 11),
                           ("robust", 14), ("robust", 15)):
        label = f"{policy}{budget}"
        draws = [seed, *range(10000, 10016)] if policy == "random" else [seed]
        totals = Counter()
        for draw in draws:
            depth, faults = traverse(plan, policy, budget, draw)
            for t, r in enumerate(depth):
                costs.append([label, draw, t, r["worlds"], r["resolved"], r["known"],
                              r["cost"], round(r["log_pool"]/r["worlds"], 10)])
            for pos, r in sorted(faults.items()):
                errors.append([label, draw, pos, r["paths"], r["resolved"], r["known"],
                               r["cost"], r["max"]])
                if pos:
                    totals.update(faults=r["paths"], repaired=r["resolved"])
            totals.update(worlds=depth[-1]["worlds"], resolved=depth[-1]["resolved"],
                          cost=depth[-1]["cost"], resolved10=depth[10]["resolved"],
                          known10=depth[10]["known"])
            totals["max"] = max(totals["max"], faults[0]["max"])
        stats[label] = dict(totals, mean=totals["cost"]/totals["worlds"])
        print(seed, label, stats[label], flush=True)
    table = audit.prev.ep.table
    files = {"efficiency.svg": chart(stats, seed),
             "depths.csv": table("policy draw turns worlds resolved known total_cost mean_log2_live", costs),
             "faults.csv": table("policy draw error_at paths resolved known total_cost max_cost", errors)}
    obj = dict(seed=seed, results=stats, retention=retention_log, trace_sha256=sha256(raw).hexdigest(),
               source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               files={name: sha256(value.encode()).hexdigest() for name, value in files.items()})
    files["sweep.json"] = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n"
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [audit.REPORT/f"seed{s}" for s in audit.PINS]:
        for name, text in evaluate(d, args.assets).items():
            if args.write:
                with (d/name).open("x", encoding="utf-8", newline="") as file:
                    file.write(text)
            else:
                require((d/name).read_bytes() == text.encode(), "Sweep drift")


if __name__ == "__main__":
    main()
