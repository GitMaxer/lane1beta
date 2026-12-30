"""Generate tabular measurements from the audited job summaries."""
from collections import Counter

import design
from analyze import READS


def table(out, header, rows):
    out.extend(["| "+" | ".join(header)+" |", "|"+"---|"*len(header)])
    for row in rows:
        assert len(row) == len(header)
        out.append("| "+" | ".join("—" if x is None else str(x) for x in row)+" |")
    out.append("")


def render(data):
    runs = data["runs"]
    out = ["# Frontier 03.3.7 · Measured outcomes", "",
           "[Design](PREREG.md) · [Receipt index](runs.csv) · [Free responses](responses.csv) · "
           "[All counters](summary.json) · [Paired outcomes](orders.svg)", "",
           "## Primary comparison", "",
           "One success requires both orders with an emitted EOS on the same event and wording. "
           "Eight opportunities per owner cover four factual events and two held wrappers. "
           "Compare the aligned turn against off and the equal-angle sham on the same trained state. "
           "The decision is made on focus-trained instances only. Lost singles are unique keys from "
           "the union of the two controls. Prior concerns the four A questions measured after wave four.", ""]
    rows = []
    for r in runs:
        c = r["comparison"]
        rows.append([r["mode"], r["seed"], *[r["arms"][arm]["joint"] for arm in ("off", "sham", "aligned")],
                     c["vs_off"], c["vs_sham"], len(c["lost_single"]), int(c["lost_silent"]),
                     c["prior_A"], c["retained_A"]])
    table(out, ["Train", "Seed", "Off", "Sham", "Aligned", "Δ off", "Δ sham", "Lost singles",
                "Lost silence", "Prior A", "Retained"], rows)
    verdict = "PASS." if data["primary"]["passed"] else "FAIL. " + ", ".join(data["primary"]["failures"])
    out.extend(["**Decision** " + verdict, "",
                "## Aggregates across three owners", "",
                "Each combination has 12 A, 12 B, 24 AB, 24 BA, 24 paired and 12 both-form opportunities. "
                "Both forms requires all four ordered responses on an event. Complete additionally "
                "requires the two single responses for each successful pair. Silence has three cases "
                "where measured. A dash means unmeasured.", ""])
    by_mode = {m: [r for r in runs if r["mode"] == m] for m in design.TEACH}
    rows, stages, detail = [], [], []
    for mode, instances in by_mode.items():
        for arm in READS:
            group = [r["arms"][arm] for r in instances]
            def count(k):
                return sum(g[k] for g in group) if all(g[k] is not None for g in group) else None

            rows.append([mode, arm, *[count(k) for k in ("A", "B", "silent", "AB", "BA",
                                                        "joint", "both_forms", "complete")]])
            e = sum((Counter(g["terminal"]) for g in group), Counter())
            stages.append([mode, arm, *[count(k) for k in ("first", "second_event", "prefix", "exact")],
                           e["early_1"], e["wrong_1"], e["early_2"], e["wrong_2"], e["repeat"], e["extra"],
                           sum(e[f"missing_{i}"] for i in (1, 2, 3))])
            by_result = sum((Counter(r["localization"][arm]["continuation"]["all"]) for r in instances), Counter())
            restricted = sum((Counter(r["localization"][arm]["continuation"]["both_single"])
                              for r in instances), Counter())
            detail.append([mode, arm, *[by_result[k] for k in ("wanted", "eos", "trained_successor",
                           "repeat", "other", "missing")], sum(restricted.values()), restricted["wanted"]])
    table(out, ["Train", "Read", "A", "B", "Silence", "AB", "BA", "Paired", "Both forms", "Complete"], rows)
    out.extend(["## Failure location", "",
                "Per 48 double questions. Each of the first four columns is cumulative. "
                "The remaining columns classify failures at the first incorrect decision, without "
                "counting later symptoms. Repeat means the last word was repeated instead of stopping.", ""])
    table(out, ["Train", "Read", "First", "Event 2", "Prefix", "Exact", "Early 1", "Wrong 1",
                "Early 2", "Wrong 2", "Repeat", "Extra", "Missing"], stages)
    out.extend(["## Second word after a correct first word", "",
                "Each first word had exactly one successor during teaching. That successor is wrong "
                "on the held event pairs. The first six columns partition correct starts. The last two columns "
                "use form 2 only and require both single questions to have been exact under that same control. "
                "The wanted second word need not be followed by EOS here.", ""])
    table(out, ["Train", "Read", "Wanted", "EOS", "Trained successor", "Repeat first",
                "Other", "Missing", "Both singles", "Wanted given both"], detail)
    out.extend(["## Learning at the physical readout", "",
                "All waves by phase. Each row gives the total number of scheduled decisions, eventful "
                "writes, correct pre-write decisions, observed EOS choices, actual spiking credit ticks "
                "and sum of the applied projector update norms. The margin is the eventful pre-write "
                "target score minus its strongest rival. Missing activity is excluded from margins.", ""])
    table(out, ["Train", "Seed", "Phase", "N", "Writes", "Correct", "EOS", "Ticks", "Delta", "Margin"],
          ([r["mode"], r["seed"], phase, *[v[k] for k in ("n", "events", "correct", "eos", "ticks", "delta", "margin")]]
           for r in runs for phase, v in r["teaching"].items()))
    out.extend(["## Physical state and source checks", "",
                "Initial match compares the two owners for the same seed. Slots counts unique single "
                "addresses with observed registrations. The next two columns count all registration statuses. "
                "Late unique counts factual address checks on the aligned panel across 40 requests for a slot. "
                "Timing sums physical ticks of the 176 lessons and 230 free responses separately. Repeats "
                "used for integrity are excluded. The termination counts cover all 230 responses.", ""])
    table(out, ["Train", "Seed", "Initial match", "Slots", "Unique", "Conflict", "Late unique",
                "Teach ticks", "Read ticks", "EOS", "Budget", "No event"],
          ([r["mode"], r["seed"], data["matched_initials"][str(r["seed"])], r["registered"],
            r["statuses"].get("unique", 0), r["statuses"].get("ambiguous", 0), r["late_traces"].get("unique", 0),
            r["training_ticks"], r["response_ticks"],
            *[r["finishes"].get(k, 0) for k in ("learned_eos", "token_budget", "no_mesh_event")]] for r in runs))
    out.extend(["## Control questions", "",
                "Copy exposes the second word and has eight opportunities. Changing the B location creates "
                "a previously taught pair in a held wording, four per owner. The next columns report single "
                "and double accuracy after withdrawing both B observations, four each. Changed B counts "
                "distinct ID sequences compared with the permitted single read. Two denied questions must "
                "match stock behavior. Raw fallback behavior may still be wrong.", ""])
    table(out, ["Train", "Seed", "Copy", "Swap", "A stable", "A correct", "A revoked set", "B revoked",
                "AB revoked", "Changed B", "Denied = stock"],
          ([r["mode"], r["seed"], *[r["controls"][k] for k in ("copy", "swapped", "unchanged_A_on_swap",
                "correct_A_on_swap", "revoked_A", "revoked_B", "revoked_AB", "revoked_B_changed", "denied")]]
           for r in runs))
    out.extend(["## Detailed free retrieval", "",
                "Sixteen doubles per owner and arm. Ranks, margins relative to EOS and median input angles "
                "in radians concern actual second events after correct starts. Unforced returns to native "
                "input once the requested roles have been consumed. Hold keeps the last direction. "
                "All five angular controls use the same explicit neutral release.", ""])
    table(out, ["Train", "Seed", "Read", "A", "B", "Silent", "AB", "BA", "Paired", "First", "Event 2",
                "Prefix", "Exact", "Rank", "Margin", "Angle", "Cosine"],
          ([r["mode"], r["seed"], arm, *[r["arms"][arm][k] for k in ("A", "B", "silent", "AB", "BA",
            "joint", "first", "second_event", "prefix", "exact", "ranks", "margin", "turns", "cosine")]]
           for r in runs for arm in READS))
    return "\n".join(out)
