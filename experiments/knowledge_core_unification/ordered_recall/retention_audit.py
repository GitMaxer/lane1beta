"""Audit the sequential panel separately. No dependency on primary outcomes."""
from collections import Counter, defaultdict
from pathlib import Path

import audit
from audit import digest, exact, require
import retention_panel as panel


def earlier_actor(keys):
    return sum({f"AB{i}.2", f"BA{i}.2"} <= keys for i in range(4))


def evaluate(state, actor):
    result = {}
    for kind in ("single", "double"):
        valid = {t.key for t in panel.queries() if t.key != "silence" and
                 int(t.key[-3])//2 == actor and len(t.answer) == (1 if kind == "single" else 2)}
        require(len(valid) == 4, "incomplete actor")
        sets = [{k for k in valid if exact(state[stage][k])} for stage in ("mid", "end")]
        a, b = sets
        result[kind] = dict(mid=len(a), end=len(b), retained=len(a & b), gained=len(b-a),
                            lost=len(a-b), lost_keys=sorted(a-b), gained_keys=sorted(b-a))
        if kind == "double":
            result["paired"] = dict(mid=earlier_actor(a), end=earlier_actor(b),
                                    retained=earlier_actor(a & b))
    return result


def audit_job(path):
    rows = audit.load(path)
    require(len(rows) == 63, "incomplete sequential records")
    tags = iter(rows)

    def take(name):
        r = next(tags)
        require(r["stage"] == name, "wrong sequential stage")
        return r

    start, init = take("start"), take("init")
    seed, first = start["seed"], start["actor"]
    require(start["mode"] == "sequential" and first == panel.FIRST[seed] and start["vocab"] == 50257
            and start["shape"] == [4, 256] and start["source"]["source_checkout_tracked_dirty"] is False
            and start["source"]["source_checkout_sha"] == "fc63705a6e763600b4e0cfe163678890131bcb50"
            and start["source"]["runtime_source_sha256"] ==
            "87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71", "sequential origin")
    labels = init["labels"]
    require(digest(init["owner"]) and len(set(labels.values())) == 4, "init")
    observed, state, owners = defaultdict(set), {}, {}
    registrations, ticks, writes = Counter(), 0, 0
    for cycle, stage in enumerate(("mid", "end")):
        for i in range(panel.PER_ACTOR):
            wave = i+1+cycle*panel.PER_ACTOR
            r = take("wave")
            require(r["wave"] == wave, "training order")
            audit.wave_receipts(r, labels, "focus", panel.schedule(seed, wave))
            for srcs, trace in zip(r["sources"], r["traces"]):
                registrations[trace["status"]] += 1
                if len(srcs) == 1 and trace["status"] == "unique":
                    observed[tuple(srcs[0]["slot"])].add(trace["row"])
            ticks += r["ticks"]
            writes += r["writes"]
        state[stage] = {}
        for trial in panel.queries():
            row = take("speech")
            require(row["block"] == stage, "mixed observations")
            audit.speech(row, trial, labels, "aligned", "release", "normal")
            for s in row["sources"]:
                if "row" in s and "direction" in s:
                    require(s["row"] in observed[tuple(s["slot"])], "no prior registration")
            state[stage][trial.key] = row
        block = take("block")
        require(block["count"] == 17 and digest(block["owner"]) and block["restored"] is True
                and block["block"] == stage and block["repeat"] == "A0.2", "sequential block")
        owners[stage] = block["owner"]
    end = take("end")
    require(next(tags, None) is None and end["owner"] == owners["end"] and end["installed"] is False
            and end["restored"] is True and end["total"] == 34 and owners["mid"] != owners["end"], "end")
    old, new = evaluate(state, first), evaluate(state, 1-first)
    silent = [exact(state[b]["silence"]) for b in ("mid", "end")]
    passed = (old["paired"]["mid"] > 0 and not old["single"]["lost"] and not old["double"]["lost"]
              and new["paired"]["end"] > new["paired"]["mid"] and not (silent[0] and not silent[1]))
    served = {stage: sum("direction" in s and "row" in s for r in state[stage].values()
                         for s in r["sources"]) for stage in state}
    summary = dict(seed=seed, first=panel.design.PEOPLE[first], old=old, new=new, passed=passed, owners=owners,
                   silence=silent, registrations=registrations, served=served, ticks=ticks, writes=writes,
                   finishes=dict(Counter(r["finish"] for g in state.values() for r in g.values())))
    return summary, state


def collect(folder):
    results, jobs = [], {}
    files = sorted(Path(folder).glob("*.jsonl"))
    require(len(files) == 3, "require all sequential jobs")
    for f in files:
        summary, state = audit_job(f)
        seed = summary["seed"]
        require(f.stem == f"{seed}-sequential" and seed not in jobs, "job identity")
        results.append(summary)
        jobs[seed, "sequential"] = dict(groups=state)
    return dict(passed=all(r["passed"] for r in results), runs=results), jobs


def render(data):
    from tables import table

    out = ["# Sequential exposure · Independent follow-up", "",
           "[Protocol](RETENTION.md) · [Free responses](sequential_responses.csv) · "
           "[Summary](sequential_summary.json) · [Run index](runs.csv)", "",
           "Midpoint follows twelve waves on the first actor. End follows twelve further waves "
           "on the other actor with no old-actor prompts. The response vocabulary and cross-location "
           "word sequences are shared. Each type of query has four opportunities per actor and seed. "
           "A lost request was exact at the midpoint and no longer exact at the end. Gains never cancel losses.", ""]
    rows = []
    for r in data["runs"]:
        for bank in ("old", "new"):
            for kind in ("single", "double"):
                a = r[bank][kind]
                rows.append([r["seed"], r["first"], bank, kind, a["mid"], a["end"],
                             a["retained"], a["gained"], a["lost"], ", ".join(a["lost_keys"]) or "—"])
    table(out, ["Seed", "First actor", "Set", "Request", "Mid", "End", "Retained", "Gained", "Lost",
                "Lost keys"], rows)
    out.extend(["## Both orders and physical evidence", "",
                "Each actor has two events. A paired success requires both orders with EOS. "
                "Slot reads count unique, qualified CA3 addresses in 24 requested slots per stage. "
                "Cold requests remain in the denominator even without a native row. Writes count "
                "eventful teacher calls among 480 scheduled decisions.", ""])
    table(out, ["Seed", "Old mid", "Old end", "New mid", "New end", "Silent mid", "Silent end",
                "Reads mid", "Reads end", "Writes", "Train ticks", "Pass"],
          ([r["seed"], *[r[g]["paired"][k] for g in ("old", "new") for k in ("mid", "end")],
            *map(int, r["silence"]), r["served"]["mid"], r["served"]["end"],
            r["writes"], r["ticks"], r["passed"]] for r in data["runs"]))
    out.extend(["**Sequential decision** "+("PASS" if data["passed"] else "FAIL")+".", "",
                "Old and new denote query identities. The same words can be emitted for either actor. "
                "This tests short sequential exposure and does not isolate a causal forgetting mechanism.", ""])
    return "\n".join(out)
