"""Independent replay of unordered credit and native readout using Python 3.11+."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.probes import audit_episode as ep, predictive_data as data
from tools.probes.audit_operator import memory_digest
from tools.probes.audit_successor import require, source_digest

REPORT = ROOT / "reports/research/predictive_reconstruction"
BASE = "cfd86e349b05bc898d50eb04637f7877c6834835"
# BPE ids of the new subjects, in predictive_data.EXTRA order.
NOUN_IDS = (7815, 10752, 17182, 12389, 10162, 8966, 14093, 7480,
            12835, 4936, 7825, 2657)


PUBLISHED = {
    71: "7bde56a706101620b304426ff4e20634d1c163d5a0e80b0b2e348db3e6e737f2",
    83: "82c08ed153c8a0963d3c8ae5e7aa693ba1ea384b518c1e7fa7b326b84bbcd265",
}


def reference(cfg):
    raw = (data.EPISODES / f"seed{cfg['seed']}" / "trace.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == ep.PUBLISHED[cfg["seed"]], "Historical native run changed")
    old, *events = [json.loads(line) for line in raw.splitlines()]
    require(cfg["base"] == BASE and cfg["kind"] == "config", "Wrong experiment")
    for k in old.keys() - {"base", "fixed", "initial", "learning_sha", "source", "versions"}:
        require(cfg[k] == old[k], f"Configuration drift {k}")
    files = set(old["source"]["files"]) | {"tools/probes/predictive_ab.py",
                                           "tools/probes/predictive_data.py"}
    require(set(cfg["source"]["files"]) == files and all(
                sha256((ROOT/p).read_bytes()).hexdigest() == h
                for p, h in cfg["source"]["files"].items()), "Live source drift")

    def get(stage):
        return {e["row"]["case_id"]: e["row"] for e in events
                if e["kind"] == "free" and e["stage"] == stage}

    return {c["key"]: c for c in cfg["cases"]}, get("original/B"), get("random/B")


def vocabulary(seed):
    """Build sentence prototypes from the original, pinned BPE observations."""
    source = (data.EPISODES / f"seed{seed}" / "learning.jsonl").read_bytes()
    require(sha256(source).hexdigest() == data.PINS[seed], "Historical learning changed")
    trial = json.loads(source.splitlines()[0])
    fixed, middle, nouns, colors = {}, {}, dict(zip(data.EXTRA, NOUN_IDS, strict=True)), {}
    for sentence, r in zip(trial["units"], trial["events"], strict=True):
        if r["status"] in ("ignored", "question"):
            fixed[sentence] = r
            continue
        words, ids = sentence[:-1].split(), r["ids"]
        nouns[words[1]] = ids[1]
        colors[words[-1]] = ids[-1]
        middle[tuple(words[3:-1])] = ids[3:-1]
    return fixed, middle, nouns, colors


def observations(trial, units, vocab, sensory):
    fixed, middle, nouns, colors = vocab
    require(trial["units"] == units and len(trial["events"]) == len(units), "Transcript drift")
    rng = random.Random(1000 + trial["seed"])
    left = len(" ".join(units))
    for n in trial["widths"]:
        require(left > 0 and n == min(left, rng.randint(1, 43)), "Chunk drift")
        left -= n
    require(not left, "Unfinished transcript")
    rows = {}
    for i, (text, r) in enumerate(zip(units, trial["events"], strict=True), 1):
        require(r["at"] == i and "," not in text, "Clock or context drift")
        if text in fixed:
            ref = fixed[text]
            require(r["status"] == ref["status"] and r.get("ids") == ref.get("ids"),
                    "Distractor drift")
            continue
        words = text[:-1].split()
        span = middle[tuple(words[3:-1])]
        ids = [383, nouns[words[1]], 318, *span, colors[words[-1]]]
        require(r == dict(at=i, status="stored", context=[], head=ids[1], span=span, ids=ids),
                "Sensory event drift")
        if sensory:
            reader, vec, axes, context = sensory
            require(reader.encode_text(text[:-1]) == ids, "BPE mismatch")
            pos = [j for j, t in enumerate(ids) if reader.clause_content_ids([t])]
            heads = [j for j in pos[:-1] if float(vec(ids[j+1]) @ context) >= .9]
            attrs = [j for j in pos if float((axes @ vec(ids[j])).norm()) >= .5]
            require(heads == [1] and attrs == [len(ids)-1], "Axis or head mismatch")
        rows[i] = r
    return rows


def replay_baseline(trial, rows):
    """Rebuild the previous algorithm including its rolling cutoffs."""
    batches = iter(trial["batches"])
    start, pending = 0, {}
    n = len(trial["events"])
    for at in [*range(128, n+1, 96), n]:
        pending.update({i: r for i, r in rows.items() if start < i <= at})
        start = at
        if at == n and not pending:
            break
        cutoff = at if at == n else at-32
        batch = next(batches, None)
        require(batch, "Missing baseline batch")
        updates = ep.verify_plan({**trial, "batches": [batch]}, pending,
                                 at=at, cutoff=cutoff, revise=True)
        require(not updates, "Unexpected baseline credit on the primary panel")
        pending = {i: pending[i] for i in batch["retained"]}
    require(next(batches, None) is None and trial["memory"] is None, "Baseline memory drift")


def solve(rows, vocab, filter_masks=None):
    """Count predicted colors directly for every sign mask, without vector products."""
    _, middle, nouns, _ = vocab
    keys = sorted(middle[tuple(p.split())] for p in data.EXPRESSIONS)
    by_head, terms = defaultdict(list), {}
    for i, r in rows.items():
        if r["head"] == nouns["banner"]:
            continue
        by_head[r["head"]].append(i)
        if r["span"]:
            suffixes = [k for k in keys if r["span"][-len(k):] == k]
            require(len(suffixes) == 1, "Ambiguous test vocabulary")
            terms[i] = keys.index(suffixes[0])
    masks = list(range(2**len(keys)))
    constraints = []
    for head, ids in sorted(by_head.items()):
        ref = rows[ids[0]]["ids"][-1]
        claims = [i for i in ids if i in terms]
        positives = sum(rows[i]["ids"][-1] == ref for i in ids if i not in terms)
        require(len(ids) == 2*len(claims), "Unbalanced test data")
        contributions = [(terms[i], rows[i]["ids"][-1] == ref) for i in claims]
        masks = [m for m in masks if sum(bool(m & (1 << k)) == same
                                        for k, same in contributions) == positives]
        coeff = [sum(1 if same else -1 for k, same in contributions if k == j)
                 for j in range(len(keys))]
        constraints.append(dict(head=head, remaining=len(masks), observed=2*positives-len(claims),
                                coefficients=coeff))
    if filter_masks is not None:
        masks = filter_masks(masks, keys, terms, by_head)
    counts = [sum((m >> j) & 1 for m in masks) for j in range(len(keys))] if masks else []
    guesses = []
    for head, ids in sorted(by_head.items()):
        for i in ids:
            if i not in terms or not masks:
                continue
            j = terms[i]
            sign = 1 if counts[j] == len(masks) else -1 if not counts[j] else 0
            choices = [f for f in ids if f not in terms and (not sign or
                       (rows[i]["ids"][-1] == rows[f]["ids"][-1]) == (sign == 1))]
            guesses.append(dict(claim=i, key=j, sign=sign, candidates=choices))
    return dict(keys=keys, tested=2**len(keys), survivors=len(masks), constraints=constraints,
                skipped=[dict(head=nouns["banner"], reason="rare_suffix")], positive=counts,
                status="inconsistent" if not masks else "resolved" if len(masks)==1 else "ambiguous",
                predictions=guesses)


def check_prediction(trial, rows, vocab, filter_masks=None):
    batch, = trial["batches"]
    expected = solve(rows, vocab, filter_masks)
    for k, v in expected.items():
        require(batch[k] == v, f"Incorrect reconstruction {k}")
    stats = {}
    order = sorted((p["key"], rows[p["claim"]]["head"], p["claim"], p["sign"])
                   for p in expected["predictions"] if p["sign"])
    require(len(order) == len(batch["writes"]), "Write count")
    for (j, _, i, sign), update in zip(order, batch["writes"], strict=True):
        ids = expected["keys"][j]
        key = tuple(ids)
        n, old = stats.get(key, (0, 0.))
        require(old in (0., sign), "Contradictory write")
        change = dict(ids=ids, support=n+1, error=sign-old, weight=float(sign))
        require(update == dict(claim=i, changes=[change]), "Operator credit drift")
        stats[key] = n+1, float(sign)
    memory = dict(version=1, rows=[[list(k), n, w] for k, (n,w) in stats.items()]) if stats else None
    require(memory == trial["memory"], "Unexplained memory")
    return stats, expected


def score(units, pairs, batch):
    """Report sign recovery and exact identity separately. Multi-way ties stay ties."""
    guesses = {p["claim"]: p for p in batch["predictions"]}
    metrics = Counter(targets=len(pairs), decided=0, correct=0, wrong=0, unique=0,
                      exact=0, covered=0, original=0, original_correct=0)
    detail = []
    for i, j in sorted(pairs.items()):
        g = guesses.get(i, {})
        sign = g.get("sign", 0)
        choices = g.get("candidates", [])
        true = 1 if units[i-1].split()[-1] == units[j-1].split()[-1] else -1
        old = units[i-1].split()[1] in data.ORIGINAL
        metrics.update(decided=int(bool(sign)), correct=int(sign == true), wrong=int(sign == -true),
                       unique=int(len(choices)==1), exact=int(choices == [j]), covered=int(j in choices),
                       original=int(old), original_correct=int(old and sign == true))
        detail.append([i, j, true, sign, len(choices), int(j in choices),
                       json.dumps(choices, separators=(",", ":")), units[i-1], units[j-1]])
    return dict(metrics), detail


def witnesses(units, pairs):
    """Two incompatible, complete explanations of precisely the same old observations."""
    owners = defaultdict(list)
    for a, b in pairs.items():
        owners[units[a-1].split()[1]].append((a, b))
    result = []
    for head, track in owners.items():
        # Exchange facts across opposite outcomes for the same subject.
        left, right = [[(a, b) for a, b in sorted(track) if units[b-1].endswith(c+".")]
                       for c in data.COLORS]
        require(len(left) == len(right) == 6, "Asymmetric legacy subject")
        for (i, j), (k, m) in zip(left, right, strict=True):
            for claim, first, second in ((i, j, m), (k, m, j)):
                value = units[claim-1].split()[-1]
                sign = 1 if value == units[first-1].split()[-1] else -1
                require(all(units[t-1].split()[1] == head for t in (claim, first, second))
                        and units[first-1] != units[second-1], "Invalid counterexample")
                result.append([claim, first, second, sign, -sign, units[claim-1],
                               units[first-1], units[second-1]])
    require(len(result) == 48 and {r[1] for r in result} == {r[2] for r in result},
            "Counterexample changed the fact inventory")
    return ep.table("claim original_fact alternative_fact original_sign alternative_sign "
                    "claim_text original_text alternative_text", sorted(result))


def chart(seed, trials, vocab):
    """A per-operator view of what is resolved and what remains ambiguous."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="926" height="685" '
           'viewBox="0 0 926 685" font-family="DejaVu Sans,sans-serif">',
           '<title>Конкурирующие гипотезы и выученные знаки</title>',
           '<rect width="926" height="685" rx="14" fill="#f3f6f9"/>']

    def label(x, y, value, size=16, color="#183349", align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'fill="{color}">{value}</text>')

    label(28, 40, f"Какие знаки удалось определить    /    seed {seed}", 23)
    label(28, 74, "В каждой колонке один полностью перемешанный поток без указаний места.", 17)
    cases = (("old", "Исходный"), ("repeat", "Повтор"), ("split", "12 предм."),
             ("more", "16 предм."), ("flip", "Подмена"), ("broken", "1 ошибка"))
    label(28, 124, "Гипотез осталось", 15)
    for i, phrase in enumerate(data.EXPRESSIONS):
        label(28, 169+37*i, phrase)
    for j, (name, title) in enumerate(cases):
        batch, = trials[name+"/B"]["batches"]
        count = batch["survivors"]
        center = 250+112*j
        label(center, 105, title, 15, align="middle")
        label(center, 130, count, 18, "#31597d", "middle")
        for i, phrase in enumerate(data.EXPRESSIONS):
            idx = batch["keys"].index(vocab[1][tuple(phrase.split())])
            value, shade, ink = "×", "#f7e3da", "#8d371b"
            if count:
                votes = batch["positive"][idx]
                if votes == count:
                    value, shade, ink = "+", "#087661", "#ffffff"
                elif not votes:
                    value, shade, ink = "−", "#3b5984", "#ffffff"
                else:
                    value, shade, ink = "?", "#dde4ed", "#42546c"
            y = 147+37*i
            svg.append(f'<rect x="{center-53}" y="{y}" width="106" height="33" '
                       f'rx="4" fill="{shade}"/>')
            label(center, y+24, value, 22, ink, "middle")
    label(28, 623, "+   Сохраняет признак         −   Меняет признак на противоположный", 17)
    label(28, 655, "?   Гипотезы расходятся       ×   Нет совместимого решения", 17)
    return "\n".join(svg + ["</svg>", ""])


def audit(directory, assets=None):
    raw = (directory/"trace.jsonl").read_bytes()
    learned = (directory/"learning.jsonl").read_bytes()
    cfg, *events, end = map(json.loads, raw.splitlines())
    seed = cfg["seed"]
    require(seed in data.PINS and sha256(learned).hexdigest() == cfg["learning_sha"],
            "Learning fingerprint")
    require(end["kind"] == "end" and end["restored"] == cfg["initial"]
            and end["release_permitted"] is False
            and end["swr_skipped_reason"] == "read_only_free_generation_no_sleep_requested",
            "Rollback failed")
    cases, before, empty = reference(cfg)
    vocab = vocabulary(seed)
    reader = vec = sensory = None
    if assets:
        import torch
        reader, vec = ep.replay(cfg, cases, {"A": before, "B": before}, assets)
        axes = torch.tensor(cfg["basis"], dtype=torch.float64)
        sensory = (reader, vec, axes, torch.tensor(cfg["context"], dtype=torch.float64))
        a, b = [axes @ vec(i) for i in vocab[-1].values()]
        require(float(torch.cosine_similarity(a, b, dim=0)) < -.9, "Not a binary axis")
    records = iter(map(json.loads, learned.splitlines()))
    trials, active, learning, details, curves = {}, {}, {}, [], []
    for variant, units, pairs in data.corpus(seed):
        if variant == "old":
            twin_csv = witnesses(units, pairs)
        for arm in "AB":
            stage = variant + "/" + arm
            t = next(records, None)
            require(t and t["stage"] == stage and t["seed"] == seed, "Training order")
            trials[stage] = t
            rows = observations(t, units, vocab, sensory)
            require(memory_digest(t["memory"]) == t["memory_sha"], "Invalid memory fingerprint")
            if arm == "A":
                replay_baseline(t, rows)
                active[stage] = {}
                batch = dict(predictions=[])
            else:
                active[stage], batch = check_prediction(t, rows, vocab)
                require(trials[variant+"/A"]["events"] == t["events"], "Different evidence")
                for c in batch["constraints"]:
                    curves.append([stage, c["head"], c["observed"], c["remaining"],
                                   json.dumps(c["coefficients"], separators=(",", ":"))])
            scores, detail = score(units, pairs, batch)
            learning[stage] = dict(**scores, units=len(units), active=len(active[stage]),
                                   status=batch.get("status", "episodic"),
                                   survivors=batch.get("survivors"), tested=batch.get("tested"),
                                   inputs=dict(Counter(r["status"] for r in t["events"])))
            details.extend([[stage, *d] for d in detail])
    require(next(records, None) is None, "Extra training records")
    ticks, checks, answers, metrics = ep.check_rollouts(
        cfg, events, end, data.ROLL, cases, before, trials, active,
        reader=reader, vec=vec, identical=())
    for event in events:
        if event["kind"] == "free" and not active[event["stage"]]:
            r = event["row"]
            require(r == empty[r["case_id"]], "Empty-memory response changed")
    # Accept only the intact pre-clarification traces against a later runtime.
    require(sha256(raw).hexdigest() == PUBLISHED[seed] or
            cfg["source"]["runtime_source_sha256"] == source_digest(), "Live source drift")
    summary = dict(seed=seed, trace_sha256=sha256(raw).hexdigest(), learning_sha256=cfg["learning_sha"],
                   previous=ep.PUBLISHED[seed], learning=learning, metrics=metrics, answers=len(answers),
                   ticks=ticks, signed_checks=checks, restored=end["restored"], projector=cfg["projector"])
    return {"operators.svg": chart(seed, trials, vocab), "witnesses.csv": twin_csv,
            "summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n",
            "candidates.csv": ep.table("stage claim fact expected_sign sign size covered candidates "
                                       "claim_text fact_text", details),
            "constraints.csv": ep.table("stage head observed remaining coefficients", curves),
            "answers.csv": ep.table("stage case family prompt expected output decision_ids finish "
                                    "exact_eos target_lag selected_lag ticks", answers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("directories", type=Path, nargs="*")
    args = parser.parse_args()
    for d in args.directories or [REPORT/f"seed{s}" for s in data.PINS]:
        files = audit(d, args.assets)
        summary = json.loads(files["summary.json"])
        if not args.directories:
            require(d.name == f"seed{summary['seed']}", "Seed directory mismatch")
        for name, value in files.items():
            dest = d/name
            if args.write:
                with dest.open("x", encoding="utf-8", newline="") as out:
                    out.write(value)
            else:
                require(dest.read_bytes() == value.encode(), f"Derived evidence drift {name}")
        print(d.name, summary["answers"], "answers", summary["ticks"], "ticks",
              summary["signed_checks"], "signed checks")
        for stage, r in summary["learning"].items():
            print(stage, r["survivors"], "hypotheses,", r["correct"], "correct signs,",
                  r["exact"], "exact links, EOS", summary["metrics"].get(stage, {}).get("exact_eos"))


if __name__ == "__main__":
    main()
