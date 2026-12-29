"""Paired source shifts and alternative worlds on frozen sensory observations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_trust as audit
from tools.probes.audit_successor import require
from tools.probes.stream_order import Reader
from tools.probes.trust_ab import BUDGET, SOURCES
from ziwago.app.tokenizer import _init_bpe_worker
from ziwago.cognition.language import clarification as old, trust
from ziwago.cognition.language.operator_memory import recognize
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256


MODES = ("clean", "two", "invert", "selective", "random_source", "noise", "coalition")


def frozen(directory, assets):
    raw = (directory/"trace.jsonl").read_bytes()
    cfg = json.loads(raw.splitlines()[0])
    seed = cfg["seed"]
    require(sha256((directory/"learning.jsonl").read_bytes()).hexdigest() == cfg["learning_sha"],
            "Acquisition file drift")
    require(cfg["source"]["runtime_source_sha256"] == audit.source_digest(), "Live source drift")
    for k, v in cfg["assets"].items():
        require(sha256((assets/"data/gpt2"/k).read_bytes()).hexdigest() == v, "Wrong tokenizer")
    paths = [str(assets/"data/gpt2"/name) for name in ("vocab.json", "merges.txt")]
    _init_bpe_worker(*paths)
    reader = Reader(CompositionalVSABPEEncoder(*paths, seed=seed), cfg)
    trial = json.loads((directory/"learning.jsonl").read_bytes().splitlines()[0])
    receipt = Flat.observe_trust_stream(reader, " ".join(trial["units"]), final=True, sources=SOURCES)
    require(receipt["events"] == trial["events"], "Full text vs chunks drift")
    initial = replace(vars(reader).pop("external_operator_stream"), pending=None)
    rows = {r["at"]: r for r in receipt["events"] if r["status"] == "stored"}
    terms = {pos: initial.space.keys.index(key) for pos, key in initial.space.key_at.items()}
    require(len(terms) == 48 and len(initial.space.pool) == 924, "Wrong pool")
    return seed, reader, initial, rows, terms


def trial(reader, initial, rows, terms, arm, mode, world, draw, bad, errors, *, carry=False):
    """Reuse the compiled transcript, never a reply, posterior or operator table."""
    target = initial.space.pool[world]
    turns = flips = 0

    def outcome(pos):
        observed = rows[pos]["ids"][-1]
        return observed, target[terms[pos]] if pos in terms else 1

    def ask(s, q):
        nonlocal turns, flips
        turns += 1
        left, ls = outcome(q["left"])
        right, rs = outcome(q["right"])
        truth = (left == right) == (ls == rs)
        rng = random.Random(draw*1000 + turns)
        lie = ((mode == "two" and turns in errors) or
               (mode == "invert" and s == bad) or
               (mode == "selective" and s == bad and q["left"] in terms and q["right"] not in terms) or
               (mode == "coalition" and s != bad and q["left"] in terms and q["right"] not in terms) or
               (mode == "random_source" and s == bad and rng.random() < .5) or
               (mode == "noise" and rng.random() < .10))
        flips += int(lie)
        return truth != lie

    if arm == "trust":
        prev = getattr(reader, "source_trust", None)
        state = replace(initial, previous=prev, checks=trust.profiles(prev))
        row = trust._advance(reader, state)
        while q := row["question"]:
            row = Flat.answer_trust(reader, q, q["source"], ask(q["source"], q))
    else:
        budget = BUDGET//3 if arm == "vote" else BUDGET
        state = old.Dialogue(initial.space, initial.plan, initial.texts, initial.plan.full,
                             None, budget, "robust", draw)
        row = old._advance(reader, state)
        while q := row["question"]:
            if arm == "vote":
                same = sum(ask(s, q) for s in SOURCES) >= 2
            else:
                same = ask(SOURCES[turns % 3], q)
            row = Flat.answer_clarification(reader, q, same)
    b, = row["batches"]
    memory = vars(reader).pop("operator_memory", None)
    if not carry:
        vars(reader).pop("source_trust", None)
    predictions = {tuple(k): int(w) for k, n, w in (memory or {}).get("rows", [])}
    signs = [predictions.get(k, 0) for k in initial.space.keys]
    for key, sign in zip(initial.space.keys, signs, strict=True):
        _, matched = recognize(memory, list(key))
        require((matched[0]["weight"] if matched else 0) == sign, "Operator readout drift")
    correct = sum(x == y for x, y in zip(signs, target, strict=True))
    wrong = sum(x == -y for x, y in zip(signs, target, strict=True))
    require(turns <= BUDGET and not hasattr(reader, "external_operator_stream"), "Session leak")
    return dict(turns=turns, flips=flips, right=correct, wrong=wrong, unknown=12-correct-wrong,
                exact=int(correct == 12), bad_write=int(wrong > 0),
                controls=sum(t["question"].get("action") == "control" for t in b["history"]),
                checks=sum(t["question"].get("action") == "cross_check" for t in b["history"]))


def chart(seed, shifts):
    """Render the rolling calibration estimate and the two query costs."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="535" viewBox="0 0 960 535">',
           '<title>Переобучение профиля a при смене ответов</title>',
           '<rect width="960" height="535" rx="14" fill="#f3f6fa"/>',
           '<g font-family="DejaVu Sans,sans-serif">']

    def label(x, y, text, size=16, color="#18324a", anchor="start", bold=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{bold}">{text}</text>')

    label(32, 41, f"Как меняется доверие к источнику a  ·  seed {seed}", 25, bold=700)
    label(32, 72, "Оценка точности по проверенным фактам после каждого сеанса", 17)
    for start, n, name, fill in [(0, 5, "Правда", "#dcefe9"), (5, 8, "Инверсия", "#f7e7d9"),
                                  (13, 8, "Снова правда", "#dcefe9")]:
        x = 81 + start*40
        svg.append(f'<rect x="{x}" y="97" width="{n*40}" height="213" fill="{fill}"/>')
        label(x+20*n, 121, name, 16, anchor="middle", bold=700)
    for y, t in [(141, "100%"), (220, "50%"), (299, "0%")]:
        label(68, y+5, t, 14, anchor="end")
        svg.append(f'<path d="M81 {y} H921" stroke="#adbdc5" stroke-dasharray="4 4"/>')
    label(32, 353, "Расход вопросов", 17, bold=700)
    for x, label_text, fill in [(280, "С профилями", "#096f66"), (500, "С чистого листа", "#8496b3")]:
        svg.append(f'<rect x="{x}" y="339" width="14" height="14" rx="3" fill="{fill}"/>')
        label(x+21, 353, label_text)
    points = []
    for i, step in enumerate(shifts):
        x, y = 101+40*i, round(299-158*step["accuracy"], 2)
        points.append(f"{x},{y}")
        svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#096f66"/>')
        for dx, r, color in [(-12, step, "#096f66"), (1, step["cold"], "#8496b3")]:
            h = 2*r["turns"]
            svg.append(f'<rect x="{x+dx}" y="{467-h}" width="11" height="{h}" fill="{color}"/>')
        label(x, 487, i+1, 13, anchor="middle")
    svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#096f66" stroke-width="3"/>')
    label(68, 387, "42", 14, anchor="end")
    label(68, 470, "0", 14, anchor="end")
    label(500, 515, "Номер сеанса", 15, anchor="middle")
    return "\n".join(svg+["</g></svg>", ""])


def evaluate(directory, assets):
    seed, reader, state, rows, terms = frozen(directory, assets)
    samples, totals = [], defaultdict(Counter)
    start = 23000 if seed == 71 else 23016
    for draw in range(start, start+16):
        rng = random.Random(draw)
        world, bad = rng.randrange(924), rng.choice(SOURCES)
        errors = sorted(rng.sample(range(1, 11), 2))
        for mode in MODES:
            for arm in ("robust", "vote", "trust"):
                scores = trial(reader, state, rows, terms, arm, mode, world, draw, bad, errors)
                totals[mode+"/"+arm].update(**scores, sessions=1)
                samples.append([draw, world, bad, *errors, mode, arm, *scores.values()])
    # Only the calibration profile persists. The target changes every session.
    shifts = []
    for i, mode in enumerate(["clean"]*5 + ["invert"]*8 + ["clean"]*8):
        draw = 100000*seed+i
        world = random.Random(draw).randrange(924)
        prior = vars(reader).pop("source_trust", None)
        cold = trial(reader, state, rows, terms, "trust", mode, world, draw, "a", [])
        if prior is not None:
            reader.source_trust = prior
        scores = trial(reader, state, rows, terms, "trust", mode, world, draw, "a", [], carry=True)
        checks = trust.profiles(reader.source_trust)["a"]
        shifts.append(dict(step=i+1, mode=mode, world=world, cold=cold, **scores, size=len(checks),
                           successes=sum(checks), accuracy=(1+sum(checks))/(2+len(checks)),
                           profile_sha=data_sha256(reader.source_trust)))
    csv = audit.prev.ep.table("draw world source error1 error2 mode arm turns flips right wrong "
                              "unknown exact bad_write controls checks", samples)
    svg = chart(seed, shifts)
    obj = dict(seed=seed, chart_sha256=sha256(svg.encode()).hexdigest(), results=dict(totals), shifts=shifts, csv_sha256=sha256(csv.encode()).hexdigest(),
               source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               learning_sha256=sha256((directory/"learning.jsonl").read_bytes()).hexdigest())
    print(seed, "sessions", len(samples), "shifts", len(shifts))
    return {"trust.svg": svg, "stress.csv": csv, "stress.json": json.dumps(obj, indent=2, sort_keys=True)+"\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for d in args.directories or [audit.REPORT/f"seed{s}" for s in audit.PINS]:
        for name, value in evaluate(d, args.assets).items():
            if args.write:
                with (d/name).open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require((d/name).read_bytes() == value.encode(), f"Stress drift {name}")


if __name__ == "__main__":
    main()
