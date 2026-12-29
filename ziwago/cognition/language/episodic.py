"""Bounded episodic consolidation for the unpaired operator stream.

There are two clocks. A sentence enters a buffer on arrival. Credit is
committed after a bounded lookahead or on explicit stream completion.
The online code sees neither sentence identifiers from a corpus nor labels.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import math

import torch

from .operator_memory import MAX_SPAN, _observation, _update, require_operator_learning
from .operator_stream import MAX_DELAY, feed_text
from .reciprocal import MIN_KEY

CAPACITY = 128
LAG = 2 * MAX_DELAY
OVERLAP = 2 * LAG
CONTEXT_THRESHOLD = .75
MIN_COVERAGE = .90


@dataclass(frozen=True)
class Visit:
    at: int
    head: int
    span: tuple[int, ...]
    axis: torch.Tensor
    context: frozenset[int] = frozenset()


def split_context(core, ids):
    """Treat a single introductory clause before a comma as ambient context."""
    cuts = [i for i,t in enumerate(ids) if core.decode_token(t).strip() == ","]
    if len(cuts) != 1:
        return frozenset(), ids
    cut, = cuts
    return frozenset(core.clause_content_ids(ids[:cut])), ids[cut+1:]


def _contexts(visits):
    """Detect changes and returns via IDF-weighted overlap of ambient words."""
    counts = Counter(token for v in visits for token in v.context)
    mass = {k:math.log((len(visits)+1)/(n+1))**2 for k,n in counts.items()}

    def overlap(a,b):
        weight = lambda items: math.fsum(mass[t] for t in items)
        return weight(a & b) / max(1e-12, math.sqrt(weight(a)*weight(b)))

    prototypes, groups = {}, defaultdict(list)
    for v in visits:
        if not v.context:
            groups[0].append(v)
            continue
        score, slot = max(((overlap(v.context,p),k) for k,p in prototypes.items()),
                          default=(0.,0))
        if score < CONTEXT_THRESHOLD:
            slot = v.at
            prototypes[slot] = v.context
        groups[slot].append(v)
    return groups


def _sign(a,b):
    cosine = float(a.axis @ b.axis)
    return (1 if cosine > 0 else -1) if abs(cosine) >= MIN_KEY else 0


def _align(rows):
    """Monotone partial assignment. Skipping two endpoints costs LAG²."""
    claims = [v for v in rows if v.span]
    facts = [v for v in rows if not v.span]
    m,n = len(claims),len(facts)
    skip = LAG**2//2
    cost = [[skip*(i+j) for j in range(n+1)] for i in range(m+1)]
    move = {}
    for i,a in enumerate(claims,1):
        for j,b in enumerate(facts,1):
            choices = [(cost[i-1][j]+skip,1), (cost[i][j-1]+skip,2)]
            gap = abs(a.at-b.at)
            if gap <= LAG and _sign(a,b):
                choices.append((cost[i-1][j-1]+gap**2,0))
            cost[i][j], move[i,j] = min(choices)
    pairs = []
    while m and n:
        step = move[m,n]
        if step == 0:
            pairs.append((claims[m-1],facts[n-1]))
        m -= step != 2
        n -= step != 1
    return pairs[::-1]


def _fragments(span):
    for size in range(min(MAX_SPAN,len(span)),0,-1):
        for start in range(len(span)-size+1):
            yield span[start:start+size]


def _revise(by_head):
    """One simultaneous pass. A subject never votes for its own revision."""
    evidence = defaultdict(list)
    for head,pairs in by_head.items():
        for a,b in pairs:
            for fragment in set(_fragments(a.span)):
                evidence[fragment].append((head,_sign(a,b)))

    def prediction(a):
        for key in _fragments(a.span):
            votes = [(h,s) for h,s in evidence[key] if h != a.head]
            if len({h for h,_ in votes}) >= 3 and abs(sum(s for _,s in votes)) == len(votes):
                return votes[0][1]
        return 0

    swaps = []
    for pairs in by_head.values():
        i = 0
        while i+1 < len(pairs):
            (a,b),(c,d) = pairs[i:i+2]
            before, after = (_sign(a,b),_sign(c,d)), (_sign(a,d),_sign(c,b))
            votes = (prediction(a), prediction(c))
            if (max(abs(a.at-d.at),abs(c.at-b.at)) <= LAG and all(after)
                    and any(votes) and all(not v or v == y != x
                    for v,x,y in zip(votes,before,after,strict=True))):
                swaps.append(dict(claims=[a.at,c.at], facts=[b.at,d.at], votes=list(votes)))
                pairs[i:i+2] = [(a,d),(c,b)]
                i += 2
            else:
                i += 1
    return swaps


def _temporal(rows, revise):
    """Separate sparse visits from repeated visits before resolving overlaps."""
    owners, assignments = defaultdict(list), {}
    for v in rows:
        owners[v.head].append(v)
    total = matched = 0
    for head,track in owners.items():
        if len(track) >= MAX_DELAY:
            pairs = _align(track)
            total += len(track)
            matched += 2*len(pairs)
        else:
            # With little history, require an isolated complementary pair.
            cuts = [0]+[i for i in range(1,len(track))
                        if track[i].at-track[i-1].at > MAX_DELAY]+[len(track)]
            pairs = []
            for start,end in zip(cuts,cuts[1:]):
                if end-start == 2:
                    pairs.extend(_align(track[start:end]))
        assignments[head] = pairs
    coverage = matched/total if total else 1.
    swaps = _revise(assignments) if revise else []
    # Midpoints can be out of order. An owner reappearing, or a pause,
    # opens a new episode. Never consolidate a lone outlier in a crowd.
    pairs = sorted((p for group in assignments.values() for p in group),
                   key=lambda p:(p[0].at+p[1].at,p[0].at))
    scenes, seen, center = [], set(), 0
    for a,b in pairs:
        midpoint = (a.at+b.at)/2
        if not scenes or a.head in seen or midpoint-center > MAX_DELAY:
            scenes.append([])
            seen.clear()
        scenes[-1].append((a,b))
        seen.add(a.head)
        center = midpoint
    return scenes, coverage, swaps, len(owners)


def plan(visits, *, revise=True):
    """Return mutually exclusive credit and diagnostics for one bounded window."""
    groups = _contexts(visits)
    scenes, coverage, swaps, owners = _temporal(groups.pop(0,[]), revise)
    episodes, chosen = [], []

    def add(group, kind, slot, reason):
        edges = [[a.at,b.at] for a,b in group]
        episodes.append(dict(kind=kind, slot=slot, pairs=edges, status=reason))
        if reason == "accepted":
            chosen.extend(group)

    for i,group in enumerate(scenes,1):
        reason = "accepted"
        if coverage < MIN_COVERAGE:
            reason = "fragmented"
        elif owners >= 3 and len(group) < 2:
            reason = "isolated"
        add(group, "temporal", i, reason)
    for slot, members in groups.items():
        # A recurring context can bridge intervening scenes. A repeated
        # owner with multiple possible facts is not a unique context key.
        tracks = defaultdict(list)
        for v in members:
            tracks[v.head].append(v)
        pairs = []
        for track in tracks.values():
            if len(track) != 2 or bool(track[0].span) == bool(track[1].span):
                continue
            a,b = track if track[0].span else track[::-1]
            if _sign(a,b):
                pairs.append((a,b))
        add(pairs, "context", slot, "accepted" if pairs else "unresolved")
    chosen.sort(key=lambda p:max(p[0].at,p[1].at))
    return chosen, dict(coverage=coverage, swaps=swaps, episodes=episodes)


@dataclass
class Session:
    revise: bool
    clock: int = 0
    partial: str = ""
    overflow: bool = False
    visits: list[Visit] = field(default_factory=list)
    batches: list[dict] = field(default_factory=list)

    def read_unit(self, core, delimiter):
        text = self.partial.strip()
        overflow = self.overflow
        self.partial, self.overflow = "", False
        if not text and not overflow:
            return None
        self.clock += 1
        event = dict(at=self.clock)
        if overflow or delimiter == "?":
            event["status"] = "overflow" if overflow else "question"
        else:
            ids = core.encode_text(text)
            context, body = split_context(core,ids)
            obs = _observation(core,body)
            event.update(ids=ids, status="ignored")
            if obs is not None:
                head,span,axis = obs
                self.visits.append(Visit(self.clock,head,tuple(span),axis,context))
                event.update(status="stored", head=head, span=span, context=sorted(context))
        return event

    def close_unit(self, core, delimiter, memory):
        event = self.read_unit(core, delimiter)
        if event and self.clock >= CAPACITY and (self.clock-CAPACITY) % (CAPACITY-OVERLAP) == 0:
            memory = self.consolidate(memory,self.clock-OVERLAP)
        return memory, event

    def consolidate(self, memory, cutoff):
        pairs,diagnostics = plan(self.visits,revise=self.revise)
        used, writes = set(), []
        for a,b in pairs:
            if min(a.at,b.at) > cutoff:
                continue
            used.update((a.at,b.at))
            memory, changes = _update(memory, a.span, float(_sign(a,b)))
            writes.append(dict(claim=a.at, fact=b.at, agreement=float(a.axis @ b.axis),
                               changes=changes))
        discarded = [v.at for v in self.visits if v.at <= cutoff and v.at not in used]
        self.visits = [v for v in self.visits if v.at > cutoff and v.at not in used]
        self.batches.append(dict(at=self.clock, cutoff=cutoff, writes=writes, discarded=discarded,
                                 retained=[v.at for v in self.visits], **diagnostics))
        return memory


@torch.no_grad()
def observe_episodic_stream(core, chunk, *, final=False, revise=True):
    """Accept unmarked transcribed text. Publish no partial state on failure."""
    require_operator_learning(core)
    if not isinstance(chunk,str) or type(final) is not bool or type(revise) is not bool:
        raise TypeError("Expected text and boolean flags")
    live = getattr(core,"external_operator_stream",None)
    if live is not None and (type(live) is not Session or live.revise != revise):
        raise ValueError("Finish the current stream before switching modes")
    session = replace(live, visits=live.visits.copy(), batches=[]) if live else Session(revise)
    before = getattr(core,"operator_memory",None)
    memory,events = feed_text(session,core,chunk,final,before)
    if final:
        if session.visits:
            memory = session.consolidate(memory,session.clock)
        vars(core).pop("external_operator_stream",None)
    else:
        core.external_operator_stream = session
    if memory is not before:
        core.operator_memory = memory
    batches,session.batches = session.batches,[]
    return dict(events=events,clock=session.clock,final=final,batches=batches)
