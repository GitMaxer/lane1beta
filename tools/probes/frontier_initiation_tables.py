"""Reproduce the 03.3.4 ledgers and measured tables from audited native logs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from tools.probes import frontier_exposure as exposure
from tools.probes.frontier_factor_tables import num, table
from tools.probes.frontier_initiation_audit import (
    ARMS, CONTROL_ARMS, EOS, contrast, lexicon, probes, read)


def tag(job):
    return str(job["seed"])+("-"+job["order"] if job["order"] else "")


def ledger(path, rows, job, *, stimuli=None):
    side = job.get("order") is not None
    extra = [] if stimuli is None else ["route_json"]
    if stimuli is None:
        stimuli = (list(exposure.lexicon())+list(exposure.trials()) if side
                   else list(lexicon(job["seed"]))+list(probes(job["seed"])))
    tests = {t.key: t for t in stimuli}

    def dump(x):
        return json.dumps(x, separators=(",", ":"), allow_nan=False)

    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow("block arm task key prompt expected_json foil cue mate ids_json output_json exact "
                   "finish ticks role row status ca3_json cosine common rank worst margin target_eos "
                   "gap eos_margins_json eos_ranks_json recovery_json frames_json feature_sha256 receipt".split()+extra)
        for r in rows:
            if r["stage"] != "response":
                continue
            t = tests[r["key"]]
            expected = None if t.task == "fallback" else [job["labels"][v] for v in t.answer]+[EOS]
            steps = r["steps"]
            w.writerow([r["block"], r["arm"], t.task, t.key, t.prompt, dump(expected), t.foil,
                        t.cue, t.mate, dump(r["ids"]), dump(r["output"]), r["exact"], r["finish"],
                        r["ticks"], r["route"].get("source"), r["route"].get("row"),
                        r["route"]["status"], dump(r["ca3"]), *[r[k] for k in (
                            "cosine", "common", "rank", "worst", "margin", "target_eos", "gap")],
                        *[dump([s[k] for s in steps]) for k in ("eos", "eos_rank", "recovery", "frames")],
                        steps[0]["feature"], r["receipt"]]+([dump(r["route"])] if extra else []))


def block(rows, name, task="relation"):
    return {r["key"]: r for r in rows if r["stage"] == "response" and r["task"] == task
            and r["block"] == name}


def relations(out, jobs, arms):
    fields = ("n", "forward", "reverse", "exact", "pairs", "scenes", "first", "absent", "correct_start",
              "termination_errors", "immediate", "second", "positive", "copies", "foil", "recovery", "ticks")
    table(out, ["Arm", "N", "F", "R", "Exact", "Pairs", "Scenes", "First", "Missing", "Starts",
                "End errors", "EOS", "Second", "Gap+", "Copies", "Foil", "Extra", "Ticks"],
          [[a]+[sum(j["arms"][a][f] for j in jobs) for f in fields] for a in arms])


def paired(out, logs, jobs, side=False):
    data = []
    for rows, j in zip(logs, jobs, strict=True):
        tests = list(exposure.trials()) if side else list(probes(j["seed"]))[:16]
        start = block(rows, "start")
        for a in (("axis",) if side else ("axis", "sham", "scene", "sustain")):
            g = block(rows, a)
            c = contrast(start, g, tests)
            data.append([tag(j), a, len(c["gained"]), len(c["lost"]), c["rescued"],
                         c["new_stops"], c["joint"], c["margin_up"], c["margin_down"], num(c["median"])])
    table(out, ["Owner", "Start vs", "Gains", "Losses", "Rescued", "New stops",
                "Joint", "Up", "Down", "Median change"], data)


def pressure(out, logs, arms):
    stats = []
    for a in arms:
        xs = [r for rows in logs for r in block(rows, a).values()]
        for i in range(3):
            values = [r["steps"][i]["eos"] for r in xs
                      if i < len(r["steps"]) and r["steps"][i]["event"]]
            if values:
                stats.append([a, i, sum(len(r["steps"]) > i for r in xs), len(values),
                              sum(x > 0 for x in values), num(median(values))])
    table(out, ["Arm", "Position", "Reached", "Observed", "EOS wins", "Median EOS margin"], stats)


def instructions(out, logs, jobs):
    data = []
    def missing(xs):
        return sum(r["finish"] == "no_mesh_event" for r in xs)

    for rows, job in zip(logs, jobs, strict=True):
        targets = {t.key: job["labels"][t.answer[0]] for t in probes(job["seed"]) if t.task == "two"}
        for a in CONTROL_ARMS:
            quiet, two, fallback = [list(block(rows, a, key).values())
                                    for key in ("silence", "two", "fallback")]
            data.append([job["seed"], a, sum(r["exact"] for r in quiet),
                         sum(bool(r["ids"]) and r["ids"][0] != EOS for r in quiet), missing(quiet),
                         sum(r["exact"] for r in two),
                         sum(r["ids"][:1] == [targets[r["key"]]] for r in two),
                         sum(len(r["ids"]) == 2 and r["ids"][-1] == EOS for r in two), missing(two),
                         sum(r["ids"] == [EOS] for r in fallback), missing(fallback)])
    table(out, ["Seed", "Arm", "Silent", "Spoke", "Missing", "Two exact", "Correct first",
                "One then EOS", "Missing", "Fallback EOS", "Missing"], data)


def matched_instructions(out, logs):
    out.extend(["## Matched instructions, exploratory", "",
                "Each triple shares the assertion and cue. Changed means that at least one of the "
                "three variants differed. Identical IDs requires equality of all three complete "
                "decision sequences. Joint success requires an exact single word and requested silence "
                "under their respective instructions. Hash changes are not effect sizes.", ""])
    data = []
    for arm in CONTROL_ARMS:
        triples = []
        for rows in logs:
            base = block(rows, arm)
            quiet = block(rows, arm, "silence")
            double = block(rows, arm, "two")
            for key, r in quiet.items():
                stem = key.split(".", 1)[1]
                triples.append((base[stem], r, double["two."+stem]))

        def changed(fn):
            return sum(len({fn(r) for r in group}) > 1 for group in triples)

        data.append([arm, len(triples), changed(lambda r: tuple(r["ca3"])),
                     changed(lambda r: r["steps"][0]["feature"]),
                     changed(lambda r: r["steps"][0]["eos"]),
                     len(triples)-changed(lambda r: tuple(r["ids"])),
                     sum(x["exact"] and y["exact"] for x, y, _ in triples)])
    table(out, ["Arm", "Triples", "CA3 changed", "Read hash changed", "EOS margin changed",
                "Identical IDs", "Joint success"], data)


def render(logs, report, other, secondary):
    jobs, side = report["jobs"], secondary["jobs"]
    out = ["# Frontier 03.3.4 · Measurements", "",
           "[Design](README.md) · [Methods](METHODS.md) · [Second study](EXPOSURE.md)", "",
           "Counts include every owner unless a subset is named. F and R each have N/2 prompts. "
           "Pairs require both independent answers to one fact, out of N/2. Scenes require four "
           "exact answers, out of N/4. First counts available first events. Missing includes "
           "any absent decision. Starts counts correct first tokens. End errors count correct starts "
           "without exact termination. EOS counts immediate stops. Second requires an immediate stop "
           "with the target uniquely second. Gap+ counts positive target-minus-alternative scores "
           "among first events. Copies count first-token cue echoes. Foil requires foil plus EOS. "
           "Extra counts recovery windows. Ticks are elapsed physical ticks.", "",
           "## Decision", "", f"Qualified seeds {report['qualified']}.", ""]
    table(out, ["Check", "Passed"], [*report["checks"].items(),
          *[(k, report[k]) for k in ("single_word", "instructions", "safe_fallback", "advance")]])
    for name, subset in (("Prior seeds", jobs[:4]), ("New seeds", jobs[4:]), ("All owners", jobs),
                         ("Qualified only", [j for j in jobs if j["qualified"]])):
        out.extend([f"## {name}", ""])
        if subset:
            relations(out, subset, ARMS)
        else:
            out.extend(["No qualifying observations.", ""])
    out.extend(["## Matched contrasts", "",
                "Each gain or loss compares exact free answers for the same owner and prompt. "
                "Rescued counts immediate EOS becoming exact. New stops count any non-immediate "
                "outcome becoming immediate EOS. Up and down count changes in target minus EOS "
                "on joint first events. Median uses these same pairs.", ""])
    paired(out, logs, jobs)
    out.extend(["## Stop competition by position", "",
                "EOS margin is EOS minus the best non-EOS token. Later positions condition on "
                "earlier free decisions. A missing event contributes no score.", ""])
    pressure(out, logs, ARMS)
    out.extend(["## Instruction controls", "",
                "Four silence requests, four two-word requests, three unmatched inputs per row. "
                "A missing event after a word counts under both spoke and missing.", ""])
    instructions(out, logs, jobs)
    matched_instructions(out, logs)
    out.extend(["## Changes by intended word, exploratory", "",
                "All primary relation prompts, paired within the same trained state. "
                "Changed counts differences in the complete decision sequence.", ""])
    by_word = {w: [] for w in exposure.WORDS}
    for rows, j in zip(logs, jobs, strict=True):
        axis, start = block(rows, "axis"), block(rows, "start")
        for t in probes(j["seed"]):
            if t.task == "relation":
                by_word[t.answer[0]].append((axis[t.key], start[t.key]))
    table(out, ["Word", "N", "Axis", "Start", "Changed", "Gained", "Lost"],
          [[word, len(pairs), sum(a["exact"] for a, _ in pairs), sum(b["exact"] for _, b in pairs),
            sum(a["ids"] != b["ids"] for a, b in pairs),
            sum(b["exact"] and not a["exact"] for a, b in pairs),
            sum(a["exact"] and not b["exact"] for a, b in pairs)] for word, pairs in by_word.items()])
    for j in jobs:
        out.extend([f"## Seed {j['seed']}", "", f"[Every output](decisions-{tag(j)}.csv)", "",
                    f"Lexical hits {len(j['lexical']['before'])}/8. "
                    f"Passed {', '.join(j['lexical']['before']) or 'none'}. "
                    f"Fallback parity {sum(j['fallback'].values())}/3. "
                    f"Correct addresses {j['arms']['start']['addressed']}/16.", ""])
        relations(out, [j], ARMS)
    out.extend(["## Matched exposure", "", f"Benefit check passed = {secondary['benefit']}. "
                "At each lexical check the original four words account for eight probes "
                "and the five added words account for ten. The final relational counts "
                "have 36 original and 28 new targets per arm and owner.", ""])
    counts = []
    for j in side:
        cells = [f"[{tag(j)}](decisions-{tag(j)}.csv)"]
        for phase in ("middle", "before"):
            cells.extend(sum(k.split(".")[0] in words for k in j["lexical"][phase])
                         for words in (exposure.WORDS[:4], exposure.WORDS[4:]))
        for a in ("axis", "start"):
            cells.extend([j["groups"][a]["old"], j["groups"][a]["new"], j["arms"][a]["pairs"]])
        counts.append(cells)
    table(out, ["Owner", "Mid old", "Mid new", "End old", "End new", "Axis old", "Axis new",
                "Axis pairs", "Start old", "Start new", "Start pairs"], counts)
    paired(out, other, side, True)
    for j in side:
        out.extend([f"### {tag(j)}", "", "Final lexical hits "+(", ".join(j["lexical"]["before"]) or "none")+".", ""])
        relations(out, [j], ("axis", "start"))
    out.extend(["## Training and restoration", ""])
    table(out, ["Owner", "Presentations", "Ticks", "Mesh updates", "Dendritic updates", "Owner digest"],
          [[tag(j), *[sum(r[k] for r in j["training"]) for k in ("presentations", "ticks", "mesh",
                                                                  "dendritic")], j["owner"]] for j in jobs+side])
    return "\n".join(out)


def write(main, side, path):
    path.mkdir(parents=True, exist_ok=True)
    for logs, r in (main, side):
        for rows, j in zip(logs, r["jobs"], strict=True):
            ledger(path/f"decisions-{tag(j)}.csv", rows, j)
    (path/"MEASUREMENTS.md").write_text(render(*main, *side), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--main", type=Path, nargs=8, required=True)
    cli.add_argument("--exposure", type=Path, nargs=4, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(read(args.main), read(args.exposure, True), args.out)
