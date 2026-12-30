"""Descriptive diagnostics beyond the primary gate. No scoring function enters native code."""
from collections import Counter
from statistics import median

import design
from audit import EOS, exact, require


def transitions(labels):
    """Single successor per training first word. Held pair successors must differ."""
    learned = {}
    for wave in range(1, design.WAVES+1):
        for t in design.lessons(wave):
            if len(t.answer) != 2:
                continue
            x, y = (labels[w] for w in t.answer)
            require(learned.setdefault(x, y) == y, "non-unique training successor")
    require(len(learned) == 4, "incomplete training pairs")
    return learned


def second(row, learned):
    x, y, eos = row["expected"]
    require(eos == EOS and learned[x] != y and x != y, "seen pair in transfer set")
    ids = row["ids"]
    if ids[:1] != [x]:
        return "start_failed"
    if len(ids) < 2:
        return "missing"
    if ids[1] == y:
        return "wanted"
    if ids[1] == EOS:
        return "eos"
    if ids[1] == learned[x]:
        return "trained_successor"
    if ids[1] == x:
        return "repeat"
    return "other"


def second_detail(group, labels):
    learned = transitions(labels)
    counts, recovered, by_role = Counter(), Counter(), {"A": Counter(), "B": Counter()}
    for key, row in group.items():
        if len(row["expected"]) != 3:
            continue
        category = second(row, learned)
        counts[category] += 1
        by_role[key[1]][category] += 1
        if key.endswith(".2") and all(exact(group[role+key[2:]]) for role in ("A", "B")):
            recovered[category] += 1
    return dict(all=dict(counts), both_single=dict(recovered), role=by_role)


def source_change(groups):
    """Change only the question's second location. The swapped ordered pair was taught."""
    rows = []
    for i in range(4):
        a, b = groups["aligned"][f"AB{i}.3"], groups["swap"][f"swap.{i}"]
        require(a["expected"][0] == b["expected"][0] and a["expected"][1] != b["expected"][1],
                "not a B-location change")
        ok = a["ids"][:1] == b["ids"][:1] == a["expected"][:1]
        rows.append(dict(event=i, first_correct=ok, original=exact(a), swapped=exact(b),
                         both=exact(a) and exact(b),
                         same_first_feature=a["paths"][0]["feature"] == b["paths"][0]["feature"]))
    return rows


def timing(groups, alternative):
    ref = groups["aligned"]
    counts = Counter()
    for key, b in groups[alternative].items():
        a = ref[key]
        if len(a["expected"]) != 3:
            continue
        want = a["expected"][:2]
        require(a["ids"][:2] == b["ids"][:2], "late intervention changed prefix")
        if a["ids"][:2] != want:
            continue
        counts["matched"] += 1
        counts["both_stop"] += exact(a) and exact(b)
        counts["release_only"] += exact(a) and not exact(b)
        counts["other_only"] += exact(b) and not exact(a)
        counts["extra_repeat"] += b["ids"][2:] == [want[1]]
        counts["missing"] += len(b["ids"]) == 2
    return dict(counts)


def collapse(g):
    """One fact at first position, followed by either stopping or another fact in form 2."""
    slots, changes = Counter(), []
    for i in range(4):
        for order in ("AB", "BA"):
            one, two = g[f"{order[0]}{i}.2"], g[f"{order}{i}.2"]
            prefix = one["expected"][:1]
            if not all(r["ids"][:1] == prefix and len(r["paths"]) >= 2
                       and r["paths"][1]["event"] for r in (one, two)):
                continue
            x, y = one["paths"][1], two["paths"][1]
            slots["matched"] += 1
            slots["same_input"] += x["delivered"] == y["delivered"]
            slots["same_feature"] += x["feature"] == y["feature"]
            slots["same_choice"] += x["winner"] == y["winner"]
            slots["both_eos"] += x["winner"] == y["winner"] == EOS
            slots["correct_switch"] += x["winner"] == EOS and y["winner"] == two["expected"][1]
            changes.append(y["score"]["target_eos"])
    return dict(slots, median_target_eos=round(median(changes), 5) if changes else None)
