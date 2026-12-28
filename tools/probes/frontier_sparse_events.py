"""03.3.1. Immutable role references, plus a bounded prompt-only adapter.

This is an experimental representation with supplied role boundaries.  It has
no access to answer IDs, candidate words, native scores, or learned weights.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType

from tools.probes.frontier_role_index_contract import blend, terminal_question, trace

ARMS = ("stock", "query", "bound", "crossed")
GROUPS = ("objects", "names", "new_objects", "new_names")
VIEWS = ("base", "swap", "para")
GAP = .05


def normalized(v):
    if not isinstance(v, tuple) or not v or len(v) > 65536:
        raise ValueError("invalid code")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
        raise ValueError("nonfinite coordinate")
    norm = math.hypot(*v)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("zero or unrepresentable direction")
    return tuple(x / norm for x in v)


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class Event:
    """The tuple of (role, identity) links is sparse. Identity codes live once."""
    scene: str
    key: str
    action: str
    links: tuple
    eligible: bool = True

    def __post_init__(self):
        if not isinstance(self.links, tuple) or len(self.links) < 2:
            raise ValueError("supply at least two links")
        if any(not isinstance(p, tuple) or len(p) != 2 for p in self.links):
            raise ValueError("invalid link")
        fields = (self.scene, self.key, self.action) + tuple(itertools.chain(*self.links))
        if not all(isinstance(s, str) and s.strip() for s in fields):
            raise ValueError("empty identifier")
        if len(dict(self.links)) != len(self.links) or type(self.eligible) is not bool:
            raise ValueError("ambiguous roles or eligibility")


@dataclass(frozen=True)
class Match:
    event: Event | None
    status: str
    score: float | None = None
    gap: float | None = None


@dataclass(frozen=True, init=False)
class SparseEvents:
    codes: MappingProxyType
    rows: tuple

    def __init__(self, codes, events):
        rows = tuple(events)
        if len({(e.scene, e.key) for e in rows}) != len(rows):
            raise ValueError("duplicate event")
        directions = {k: normalized(v) if v is not None else None for k, v in codes.items()}
        if len({len(v) for v in directions.values() if v is not None}) > 1:
            raise ValueError("mixed widths")
        if any(k not in directions for e in rows for _, k in e.links):
            raise ValueError("dangling link")
        object.__setattr__(self, "codes", MappingProxyType(directions))
        object.__setattr__(self, "rows", rows)

    def match(self, scene, action, cues, *, floor=.5):
        """Conjunction across known roles. Never score a missing filler.

        A missing competitor code makes the comparison unavailable rather
        than artificially improving the rank of the remaining events.
        """
        if not cues or not -1 <= floor <= 1:
            raise ValueError("empty query or invalid threshold")
        cue = {r: normalized(v) if v is not None else None for r, v in cues.items()}
        scores = []
        for e in self.rows:
            if not e.eligible or (e.scene, e.action) != (scene, action):
                continue
            links = dict(e.links)
            if not cue.keys() <= links.keys():
                continue
            terms = []
            for role, q in cue.items():
                x = self.codes[links[role]]
                if q is None or x is None:
                    return Match(None, "missing_code")
                terms.append(dot(q, x))
            scores.append((min(terms), e))
        if not scores:
            return Match(None, "no_event")
        scores.sort(key=lambda t: -t[0])
        score, winner = scores[0]
        gap = score - scores[1][0] if len(scores) > 1 else None
        if score < floor:
            return Match(None, "weak", score, gap)
        if gap is not None and gap <= GAP:
            return Match(None, "ambiguous", score, gap)
        return Match(winner, "ok", score, gap)


def make_panel():
    """Balanced target, mention order and focus contrasts. Evaluation only."""
    data = (("lantern", "basket"), ("John", "Jon"), ("violin", "teapot"), ("Mark", "Marc"))
    rows = []
    for group, entities in zip(GROUPS, data, strict=True):
        names = group.endswith("names")
        for view in VIEWS:
            colors = ("white", "black") if view == "swap" else ("black", "white")
            order = (1, 0) if view == "para" else (0, 1)
            facts = [f"{entities[i]} wears {colors[i]}" if names else
                     f"the {entities[i]} is {colors[i]}" for i in order]
            body = " and ".join(facts)
            for i, x in enumerate(entities):
                question = f"Which color does {x} wear?" if names else f"Which color is the {x}?"
                rows.append((f"{group}.{view}.{i}", body[0].upper()+body[1:]+". "+question, colors[i]))
    return tuple(rows)


PANEL = make_panel()
PAIRS = tuple((f"{g}.{kind}.{i}", "same" if kind == "para" else "different",
               f"{g}.base.{i}", f"{g}.{v}.{j}")
              for g in GROUPS for i in (0, 1)
              for kind, v, j in (("assignment", "swap", i), ("para", "para", i),
                                 ("joint", "para", 1-i))) + tuple(
    (f"{g}.focus.{v}", "different", f"{g}.{v}.0", f"{g}.{v}.1")
    for g in GROUPS for v in VIEWS)


def split_frame(prompt):
    """Controlled scaffold: two parallel clauses, differing at two positions.

    The first differing span supplies a key. The payload is the entire clause.
    Unsupported shapes fall through unchanged. No general role induction.
    """
    suffix = terminal_question(prompt)
    if not suffix:
        return None
    body = prompt.strip()[:-len(suffix)].rstrip()
    if not body.endswith(".") or any(p in body[:-1] for p in ".?!;"):
        return None
    parts = body[:-1].split(" and ")
    if len(parts) != 2:
        return None
    a, b = [s.split() for s in parts]
    if not 3 <= len(a) == len(b) <= 16:
        return None
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x.casefold() != y.casefold()]
    if len(diff) != 2 or diff[1] <= diff[0] + 1:
        return None
    if diff[0] > 0:
        a[0], b[0] = a[0].casefold(), b[0].casefold()
    return ((a[diff[0]], " ".join(a)), (b[diff[0]], " ".join(b))), suffix


def route(prompt, encode):
    """Read two sparse identity -> whole-clause events with question cues."""
    frame = split_frame(prompt)
    if not frame:
        return None, None, {"status": "unsupported"}
    parts, question = frame
    q = trace(encode(question))
    codes, rows = {}, []
    for i, (key, clause) in enumerate(parts):
        k, c = "k"+str(i), "c"+str(i)
        codes[k], codes[c] = trace(encode(key)), trace(encode(clause))
        rows.append(Event("local", str(i), "describe", (("key", k), ("clause", c))))
    store = SparseEvents(codes, rows)
    # No output-dependent pooling. Every question word is a possible address.
    hits = [store.match("local", "describe", {"key": trace(encode(w))}, floor=.80)
            for w in question[:-1].split()]
    keys = {m.event.key for m in hits if m.event}
    if len(keys) != 1:
        return q, None, {"status": "unresolved", "matches": len(keys)}
    selected = next(iter(keys))
    def payload(row):
        return store.codes[dict(row.links)["clause"]]
    chosen, other = (rows if selected == "0" else rows[::-1])
    term = tuple((x-y)/2 for x, y in zip(payload(chosen), payload(other), strict=True))
    return q, term, {"status": "addressed", "selected_row": int(selected),
                     "term_norm": math.hypot(*term), "links": 4}


def intervene(base, prompt, arm, encode):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "stock":
        return blend(base, ()), {"status": "stock"}
    q, event, receipt = route(prompt, encode)
    terms = (q,) if q is not None else ()
    if event is not None and arm in ("bound", "crossed"):
        terms += (event if arm == "bound" else tuple(-x for x in event),)
    return blend(base, terms), receipt


def worlds():
    return tuple(Event(str(s), f"{a}{b}", "coincide",
                       (("u", f"u{a}"), ("v", f"v{b}"), ("w", f"w{a^b^s}")))
                 for s, a, b in itertools.product(range(2), repeat=3))


def parity(reference, test):
    """Offline readout. Two synthetic worlds of actual native identity codes.

    Recalled references are diagnostics only and cannot enter free generation.
    """
    rows = worlds()
    counts = [Counter(p for e in rows if e.scene == str(s)
                      for p in itertools.combinations(e.links, 2)) for s in range(2)]
    if counts[0] != counts[1] or len(counts[0]) != 12:
        raise ValueError("broken negative control")
    mem = SparseEvents(reference, rows)
    tally = Counter()
    for e in rows:
        for missing, truth in e.links:
            cues = {r: test[k] for r, k in e.links if r != missing}
            m = mem.match(e.scene, e.action, cues)
            if m.event:
                tally["correct" if dict(m.event.links)[missing] == truth else "wrong"] += 1
            else:
                tally[m.status] += 1
    return dict(tally)
