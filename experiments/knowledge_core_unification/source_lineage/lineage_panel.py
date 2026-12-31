"""Paired source interventions on the receiver's frozen relation panel."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import panel
from indexed_core import IndexedKnowledge
from knowledge_core import Cue, Evidence, KnowledgeCore
from witness_fabric import WitnessFabric
from lineage import LineageReader

HERE = Path(__file__).resolve().parent
RECEIVER = "7f2f63349d0a348148ecf42826e6daf2cab6f6e3"
SCENARIOS = ("clean", "copy", "shared_true", "overlap", "rescued", "third",
             "resilient", "stale", "corrected", "unbound", "hidden_copy", "hidden_triple")
ROLES = ("giver", "receiver", "context")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def make_cues(owner, query):
    """Two fixture cue receipts per role, unchanged across all fact interventions."""
    if query.operation != "partner" or query.source_status != "witnessed":
        return None
    cues = []
    for span in (query.cue, query.context):
        refs = tuple((f"{query.source_id}/{span.role}/{i}", f"cue-{i}") for i in range(2))
        for event, group in refs:
            owner.observe_cue(panel.SCOPE, query.source_id, span.role, span.literal, event, group)
        cues.append(Cue(span.role, span.literal, refs, query.source_id))
    return tuple(cues)


def build(scenario, seed, alias, indexed):
    owner = KnowledgeCore(ROLES)
    rng = np.random.default_rng(seed)
    same = rng.normal(size=64)
    for name in (*panel.NAMES, *panel.CONTEXTS, "reserve archive"):
        code = rng.normal(size=64)
        owner.add_anchor(name, same if alias and name in panel.NAMES else code)
    backend = IndexedKnowledge(owner) if indexed else owner
    guarded = LineageReader(backend)
    first = {}
    for w in panel.observed_facts():
        c = w.context.literal
        if scenario in ("copy", "hidden_copy", "hidden_triple") and c in panel.CONTEXTS:
            # Same intervention as the existing panel's context-swap control.
            other = panel.CONTEXTS[1-panel.CONTEXTS.index(c)]
            w = panel.observed_fact(w.source_id, w.group, w.giver.literal,
                                    w.receiver.literal, other, int(w.source_id[-1]))
        w.validate()
        conflict = c == "reserve archive"
        occ = "disputed" if conflict else w.source_id.rsplit("-", 1)[0]
        bindings = tuple((s.role, s.literal) for s in (w.giver, w.receiver, w.context))
        e = Evidence(panel.SCOPE, w.source_id, occ, w.source_id, w.group, -1, "append", bindings)
        if conflict:
            guarded.observe(e, origins=(w.group,))
            continue
        if occ not in first:
            roots = ("wire", "desk-A") if scenario == "overlap" else ("desk-A",)
            first[occ] = e, guarded.observe(e, origins=roots)
            continue
        original, parent = first[occ]
        if scenario in ("copy", "shared_true", "stale", "corrected", "rescued"):
            guarded.observe(e, parents=(parent,))
        elif scenario == "overlap":
            guarded.observe(e, origins=("desk-B", "wire"))
        elif scenario == "unbound":
            backend.observe(e)
        else:
            guarded.observe(e, origins=("desk-B",))
        if scenario in ("stale", "corrected"):
            guarded.observe(replace(original, expected=0, operation="replace",
                                    event_id=original.event_id+"/rev1"), origins=("desk-A",))
            if scenario == "corrected":
                guarded.observe(replace(e, expected=0, operation="replace",
                                        event_id=e.event_id+"/rev1"), origins=("desk-B",))
        if scenario in ("third", "resilient", "rescued", "hidden_triple"):
            extra = replace(e, event_id=occ+"/extra", group="third-party", witness="extra")
            roots = ("desk-A",) if scenario == "third" else ("desk-C",)
            guarded.observe(extra, origins=roots)

    queries = [(q, make_cues(owner, q)) for q in panel.source_panel()]
    return owner, backend, guarded, queries


def snapshot(owner):
    return digest([sorted(owner.epochs.items()), sorted(owner._cue_receipts.items()),
                   [owner.anchors.digest(name) for name in owner.anchors.mapping()],
                   [asdict(event) for event, _ in owner.witnesses.events.values()],
                   [asdict(w) for w in owner.witnesses.latest.values()]])


def evaluate(scenario, seed, alias, indexed):
    owner, backend, guarded, queries = build(scenario, seed, alias, indexed)
    before = snapshot(owner)
    results, elapsed = [], []
    for q, cues in queries:
        if cues is None:
            results.append((q, None, None, None))
            continue
        dst = "receiver" if q.cue.role == "giver" else "giver"
        args = panel.SCOPE, cues, dst
        a = backend.query(*args)
        b = guarded.query(*args)
        strict = guarded.query(*args, require_resilient=True)
        for review in (b, strict):
            check(not review.answer.execution_permitted, "execution authority")
            if review.answer.status == "observed" or a.status != "observed":
                check(review.answer == a, "changed upstream answer")
            else:
                check(not any((review.answer.identity, review.answer.direction, review.answer.proof,
                               review.answer.geometry, review.answer.candidates)), "veto leaked fields")
        results.append((q, a, b, strict))
        # Alternate order within the pair. Record warm query wall times.
        if scenario == "clean" and not alias and q.split != "negative":
            for j in range(8):
                pair = {}
                calls = (backend.query, guarded.query)
                for k in ((0, 1) if j % 2 == 0 else (1, 0)):
                    start = time.perf_counter_ns()
                    calls[k](*args)
                    pair[k] = time.perf_counter_ns()-start
                elapsed.append((seed, int(indexed), q.source_id, j, pair[0], pair[1]))
    check(snapshot(owner) == before, "source or anchor mutation")
    # Scoring only. No teacher response enters the owner, query, metadata or geometry.
    teacher = panel.TeacherLedger(panel.observed_facts())
    rows = []
    for q, a, b, strict in results:
        if a is None:
            rows.append([seed, int(alias), scenario, q.source_id, q.split, "excluded",
                         "excluded", "excluded", q.operation, 0, "", "", "", "", "", "", "", ""])
            continue
        answer = teacher.answer(q)
        standard = answer.get("response")
        received = (a, b.answer, strict.answer)
        grades = [("correct" if r.identity == standard else "wrong")
                  if r.status == "observed" else "withheld" for r in received]
        if q.split == "negative":
            check(all(g == "withheld" for g in grades), "unsupported answer")
            check(a.status == answer["status"], "changed negative status")
        else:
            check(answer["status"] == "known", "incomplete teacher")
        rows.append([seed, int(alias), scenario, q.source_id, q.split, *grades, b.reason,
                     len(b.critical_origins), a.status, b.answer.status, strict.answer.status,
                     standard, *(r.identity for r in received), digest(asdict(a))])
    return rows, elapsed


def table(header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    return stream.getvalue()


def benchmark():
    fixture = panel.audit()
    rows, times, summary = [], [], {}
    for scenario in SCENARIOS:
        for seed in panel.SEEDS:
            for alias in (False, True):
                plain, t = evaluate(scenario, seed, alias, False)
                sparse, u = evaluate(scenario, seed, alias, True)
                check(plain == sparse, "full answer or status drift between UKC01 and UKC02")
                rows.extend(plain)
                times.extend(t+u)
        case = [r for r in rows if r[2] == scenario and r[0] == panel.SEEDS[0]
                and not r[1] and r[4] not in ("negative", "held_chain")]
        check(len(case) == 40, "positive inventory")
        for r in rows:
            if r[2] == scenario and r[4] not in ("negative", "held_chain"):
                check(r[5:13] == next(x for x in case if x[3] == r[3])[5:13], "alias or seed drift")
        summary[scenario] = {key: dict(Counter(r[k] for r in case))
                             for k, key in enumerate(("base", "guard", "strict", "reason"), 5)}
    # Hold the entire upstream answer fixed, including proof and direction.
    upstream = {(r[0], r[1], r[2], r[3]): r[-1] for r in rows}
    for (seed, alias, scenario, source), value in upstream.items():
        control = {"hidden_copy": "copy", "shared_true": "clean", "overlap": "clean",
                   "unbound": "clean", "third": "resilient", "rescued": "resilient"}.get(scenario)
        if control:
            check(value == upstream[seed, alias, control, source], "intervention changed base")
    body = table("seed alias scenario source split base guard strict reason critical "
                 "base_status guard_status strict_status expected base_id guard_id strict_id "
                 "answer_sha256", rows)
    files = [Path(inspect.getsourcefile(x)) for x in (KnowledgeCore, IndexedKnowledge,
             WitnessFabric, panel, LineageReader)] + [Path(__file__), HERE/"test_lineage.py",
                                                     HERE/"verify.py"]
    report = dict(receiver=RECEIVER, panel_sha256=fixture["source_sha256"],
                  seeds=panel.SEEDS, scenarios=summary, paired_rows=len(rows),
                  inventory_per_case=dict(Counter(r[4] if r[5] != "excluded" else "excluded"
                                                  for r in rows[:len(panel.source_panel())])),
                  versions=dict(python=platform.python_version(), numpy=np.__version__),
                  sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  rows_sha256=sha256(body.encode()).hexdigest())
    return body, json.dumps(report, sort_keys=True, indent=2)+"\n", times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Create fresh evidence in an absent directory")
    args = parser.parse_args()
    rows, summary, times = benchmark()
    files = {"rows.csv": rows, "summary.json": summary}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        files["timings.csv"] = table("seed indexed query repeat base_ns guard_ns", times)
        for name, body in files.items():
            with (args.out/name).open("x", encoding="utf-8", newline="") as out:
                out.write(body)
    else:
        directory = HERE / "evidence"
        check((directory/"rows.csv").read_bytes() == rows.encode(), "drift in rows.csv")
        saved = json.loads((directory/"summary.json").read_text(encoding="utf-8"))
        actual = json.loads(summary)
        recorded, running = saved.pop("versions"), actual.pop("versions")
        if recorded != running:
            print("recorded", recorded, "running", running)
        check(saved == actual, "drift in summary.json")
    for indexed in (0, 1):
        pairs = [r[-2:] for r in times if r[1] == indexed]
        print("indexed", indexed, "pairs", len(pairs), "median ns",
              [statistics.median(c) for c in zip(*pairs)])
    print("verified", sha256(rows.encode()).hexdigest())


if __name__ == "__main__":
    main()
