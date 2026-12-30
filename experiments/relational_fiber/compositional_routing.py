"""RFC19 bounded, evidence-calibrated compositional routing.

Detached from native/runtime authority. An immutable RFC18 fitted bank and
observed chronological endpoint journal determine all predictions. No
teacher labels, phase IDs, target tokens or future states enter routing.
"""
from dataclasses import dataclass
import json
import math
import numpy as np

from semantic_operators import (
    OperatorFrame, Observation, restore as restore_bank, _cue, _loss,
    MAX_HOPS, MAX_ROWS_TOTAL, MAX_WORLDS, RISK_LIMIT, STATE_LIMIT,
)
from semantic_atlas import _json, _unique, _id
from semantic_genome import digest
from emergent_roles import _frozen
from atlas_adaptation import MAX_CHECKPOINT_BYTES

BEAM_WIDTH = 4
MAX_GROUPS = MAX_HOPS
MAX_ROUTES = BEAM_WIDTH + MAX_GROUPS
MAX_ROUTE_WORLDS = 256
CREDIT_DECAY = .80
GUARD_DECAY = .82
TEMPERATURE = 4.
MIN_SUPPORT = 4.
MIN_SKILL = .035
POLICIES = ("hard", "beam", "guarded", "fast_guard")
SHOCK_HARM = -.15
SHOCK_RECOVERY = .08
SHOCK_WAIT = 3
SHOCK_ALPHA_CAP = .65


def _hints(actions, hints):
    """Fixed two-axis per-action manifold cue. Bins, not arbitrary IDs.

    An absent action entry is rejected, not inferred; unknown cue axes
    use None. The action grouping is observed, not semantic role inference.
    """
    if type(actions) is not tuple or not 1 <= len(actions) <= MAX_HOPS or not all(_id(a) for a in actions):
        raise ValueError("invalid ordered actions")
    groups = tuple(dict.fromkeys(actions))
    if type(hints) is not tuple or len(hints) != len(groups):
        raise ValueError("one ordered two-axis cue per group")
    result = {}
    for action, row in zip(groups, hints):
        if type(row) is not tuple or len(row) != 3 or row[0] != action:
            raise ValueError("cue action scope")
        result[action] = (_cue(row[1]), _cue(row[2]))
    return groups, result


def _cells(pair):
    return ("all", "a:" + pair[0], "b:" + pair[1], "ab:" + pair[0] + ":" + pair[1])


def _finite_state(v, radius):
    return (np.isfinite(v).all() and np.max(np.abs(v)) <= STATE_LIMIT
            and math.isfinite(radius) and radius <= RISK_LIMIT)


@dataclass(frozen=True, eq=False)
class RouteTicket:
    start: Observation
    actions: tuple
    hints: tuple
    primary: tuple
    candidates: tuple  # (ordered version tuple, score, forecast or None, radius)
    rivals: tuple      # (action, alternative ordered version tuple)
    raw: np.ndarray
    prediction: np.ndarray
    weights: tuple
    alpha: float
    gate: tuple
    work: tuple


class CompositionalRouter:
    def __init__(self, bank_blob, *, bank_digest, frame_id, source_digest=None, policy="guarded"):
        if policy not in POLICIES:
            raise ValueError("routing policy")
        bank = restore_bank(bank_blob, expected_digest=bank_digest, frame_id=frame_id, source_digest=source_digest)
        if not bank.operators or any(e["kind"] != "fit" for e in bank.history):
            raise ValueError("fitted-only bank required")
        self._bank = bank
        self.bank_blob = bank_blob
        self.bank_digest = bank_digest
        self.frame = bank.frame
        self.policy = policy
        self.credit = {}
        self.guard = {}
        self.veto = 0
        self.history = []
        self.worlds = set()
        self.events = set()
        self.rows = 0
        self.pending = None
        self._bytes = len(bank_blob)

    def _fresh(self, o):
        self._bank._check(o)
        if (o.world in self.worlds or o.world in self._bank.worlds
                or set(o.events) & self.events or set(o.events) & self._bank.events
                or len(self.worlds) >= MAX_ROUTE_WORLDS
                or len(self.worlds) + len(self._bank.worlds) >= MAX_WORLDS
                or self.rows + self._bank.rows + len(o.events) > MAX_ROWS_TOTAL):
            raise ValueError("replayed observation or route budget")

    def _score(self, action, version, pair):
        cells = _cells(pair)
        n, v = self.credit.get((action, cells[0], version), (0., 0.))
        # Hierarchical shrinkage: global -> two independent axes -> joint
        # cell. A missing cue remains a valid bin, not a hidden regime ID.
        prior = .35 * v * n / (n + 2.)
        values = []
        for cell in cells[1:3]:
            n, v = self.credit.get((action, cell, version), (0., 0.))
            values.append((n * v + 3. * prior) / (n + 3.))
        prior = .5 * sum(values)
        n, v = self.credit.get((action, cells[3], version), (0., 0.))
        return (n * v + 3. * prior) / (n + 3.)

    def _rank(self, action, pair):
        keys = self._bank.actions.get(action, ())
        if not keys:
            raise ValueError("unobserved action")
        score = {k: self._score(action, k, pair) for k in keys}
        rank = tuple(sorted(keys, key=lambda k: (-score[k], -keys.index(k), k)))
        return rank, score

    def _assign(self, actions, groups, cells):
        ranks = {a: self._rank(a, cells[a]) for a in groups}
        # Search group assignments, not individual occurrences. All
        # repeated occurrences use the same chosen version. The beam
        # has <=4 partial assignments after EACH group.
        beam = [((), (), 0.)]
        expansions = 0
        for a in groups:
            rank, scores = ranks[a]
            proposed = [(ids + (k,), indices + (i,), score + scores[k])
                        for ids, indices, score in beam for i, k in enumerate(rank)]
            expansions += len(proposed)
            beam = sorted(proposed, key=lambda x: (-x[2], x[1], x[0]))[:BEAM_WIDTH]
        position = {a: i for i, a in enumerate(groups)}
        def full(keys):
            return tuple(keys[position[a]] for a in actions)
        primary_assignment = tuple(ranks[a][0][0] for a in groups)
        primary = full(primary_assignment)
        routes = {full(ids): score for ids, _, score in beam}
        assert primary in routes
        rivals = []
        for a in groups:
            rank, scores = ranks[a]
            if len(rank) < 2:
                continue
            keys = list(primary_assignment)
            keys[position[a]] = rank[1]
            path = full(keys)
            score = sum(ranks[b][1][k] for b, k in zip(groups, keys))
            routes.setdefault(path, score)
            rivals.append((a, path))
        assert len(routes) <= MAX_ROUTES
        return primary, routes, tuple(rivals), expansions

    def _predict_paths(self, start, routes):
        # Shared prefix trie. Cache even a failed prefix; no invalid
        # continuation is evaluated. Risk follows RFC18 gain/radius proxy.
        cache = {(): (start.values, 0.)}
        work = dict(route_count=len(routes), theoretical_assignments=0,
                    expansions=0, prefix_calls=0, naive_calls=0, prefix_macs=0,
                    naive_macs=0, mix_macs=0, guard_macs=0)
        results = []
        for ids, score in routes.items():
            x, radius = cache[()]
            for i, k in enumerate(ids, 1):
                prev = ids[:i-1]
                prefix = ids[:i]
                x, radius = cache[prev]
                if x is None:
                    break
                op = self._bank.operators[k]
                cost = len(start.events) * self._bank._macs(op)
                work["naive_calls"] += 1
                work["naive_macs"] += cost
                if prefix not in cache:
                    v = self._bank._apply(op, x)
                    r = radius * op.gain + op.radius
                    okay = _finite_state(v, r)
                    cache[prefix] = (_frozen(v) if okay else None,
                                     float(r) if math.isfinite(r) else RISK_LIMIT + 1.)
                    work["prefix_calls"] += 1
                    work["prefix_macs"] += cost
                x, radius = cache[prefix]
                if x is None:
                    break
            results.append((ids, float(score), x, radius))
        return tuple(results), work

    @staticmethod
    def _bucket(groups, hints, actions, valid):
        # Fixed coarse cells, bounded and based solely on issue-time data.
        present = sum(v != "missing" for a in groups for v in hints[a])
        availability = "none" if present == 0 else "all" if present == 2*len(groups) else "partial"
        return "g" + str(min(3, valid)) + ":" + availability + ":" + ("long" if len(actions) >= 5 else "short")

    def _gate(self, bucket):
        # Paired error improvement, normalized per closed world. Decayed
        # prior only; no claim of a frequentist confidence guarantee.
        n, cross, energy, skill = self.guard.get("all", (0., 0., 0., 0.))
        local_n, lc, le, ls = self.guard.get(bucket, (0., 0., 0., 0.))
        # Prior pseudo-count of 2 worlds for rare bins.
        den = local_n + 2.
        c = (lc + 2.*cross / max(n, 1e-12)) / den
        e = (le + 2.*energy / max(n, 1e-12)) / den
        s = (ls + 2.*skill / max(n, 1e-12)) / den
        gskill = skill / max(n, 1e-12)
        # Full mixture must have recent paired positive skill in both the
        # pooled and availability strata. Shrink the least-squares blend
        # toward persistence, so unsupported/noisy cues cost less.
        if n < MIN_SUPPORT or local_n < 1. or min(s, gskill) <= MIN_SKILL or e <= 1e-12:
            return 0., (bucket, n, local_n, gskill, s)
        alpha = float(np.clip(c / e - .10, 0., 1.)) * min(1., n / 5.)
        return alpha, (bucket, n, local_n, gskill, s)

    def issue(self, start, actions, hints):
        if self.pending is not None:
            raise ValueError("live route ticket")
        self._fresh(start)
        groups, cells = _hints(actions, hints)
        primary, routes, rivals, expansions = self._assign(actions, groups, cells)
        candidates, work = self._predict_paths(start, routes)
        work["expansions"] = expansions
        work["theoretical_assignments"] = math.prod(len(self._bank.actions[a]) for a in groups)
        by = {q[0]: q for q in candidates}
        valid = [q for q in candidates if q[2] is not None]
        weights = ()
        raw = start.values
        if valid:
            # Mixture over unique COMPLETE paths, including already-paid
            # grouped alternatives. No mean of action matrices, no hidden
            # combinatorial suffix search.
            scores = np.asarray([q[1] for q in valid])
            weights_arr = np.exp(TEMPERATURE * (scores - scores.max()))
            weights_arr /= weights_arr.sum()
            weights = tuple((q[0], float(w)) for q, w in zip(valid, weights_arr))
            if len(valid) == 1:
                raw = valid[0][2]
            else:
                raw = _frozen(sum(w*q[2] for q,w in zip(valid,weights_arr)))
                work["mix_macs"] = len(valid)*start.values.size
        bucket = self._bucket(groups, cells, actions, len(rivals))
        alpha, gate = self._gate(bucket)
        if self.policy == "fast_guard":
            alpha = 0. if self.veto else min(alpha,SHOCK_ALPHA_CAP)
            gate = (*gate,self.veto)
        if self.policy == "hard":
            prediction = by[primary][2]
            if prediction is None:
                prediction = start.values
            alpha = 1. if by[primary][2] is not None else 0.
            # Still score raw candidate once to keep paired diagnostics
            # and compute cost matched across hard/beam/guard policies.
        elif self.policy == "beam":
            prediction = raw
            alpha = 1. if valid else 0.
        else:
            if not valid:
                alpha = 0.
            prediction = start.values if alpha == 0. else raw if alpha == 1. else _frozen(
                (1.-alpha)*start.values + alpha*raw)
            if 0. < alpha < 1.:
                work["guard_macs"] = 2*start.values.size
        t = RouteTicket(start, actions, hints, primary, candidates, rivals, raw,
                        prediction, weights, alpha, gate, tuple(sorted(work.items())))
        self.pending = t
        return t

    def observe(self, t, actual):
        if t is not self.pending or t is None:
            raise ValueError("unmatched route ticket")
        self._bank._pair(t.start, actual)
        y = actual.values
        by = {q[0]: q for q in t.candidates}
        hard = by[t.primary][2]
        raw_loss = _loss(t.raw,y)
        null = _loss(t.start.values,y)
        loss = _loss(t.prediction,y)
        hard_loss = _loss(t.start.values if hard is None else hard,y)
        _, cells = _hints(t.actions,t.hints)
        updates = []
        comparisons = []
        # Exactly ONE paired comparison per ambiguous group, anchored to
        # the same primary full path. No credit for repeated occurrences
        # or for invalid paths, no extra comparisons from beam width.
        for a,path in t.rivals:
            alt = by[path][2]
            if hard is None or alt is None:
                continue
            al = _loss(alt,y)
            adv = (al-hard_loss)/max(al,hard_loss,1e-10)
            k1 = t.primary[t.actions.index(a)]
            k2 = path[t.actions.index(a)]
            comparisons.append((a,k1,k2,hard_loss,al,adv))
            for cell in _cells(cells[a]):
                for k,v in ((k1,adv),(k2,-adv)):
                    key = (a,cell,k)
                    n,s = self.credit.get(key,(0.,0.))
                    updates.append((key,(CREDIT_DECAY*n+1.,CREDIT_DECAY*s+(1.-CREDIT_DECAY)*v)))
        # Observable alignment of raw direction versus persistence, not
        # fitted on current issue. Keep bounded relative statistics.
        dx = t.raw-t.start.values
        target = y-t.start.values
        denom = max(raw_loss,null,1e-10)
        cross = float(np.mean(dx*target))/denom
        energy = float(np.mean(dx*dx))/denom
        skill = (null-raw_loss)/denom
        new_guard = []
        if t.weights:
            for cell in ("all",t.gate[0]):
                old = self.guard.get(cell,(0.,0.,0.,0.))
                new_guard.append((cell,tuple(GUARD_DECAY*a+b for a,b in zip(old,(1.,cross,energy,skill)))))
        candidate_losses = [(ids, None if pred is None else _loss(pred,y), radius)
                            for ids,score,pred,radius in t.candidates]
        veto_next = self.veto
        if self.policy == "fast_guard" and t.weights:
            if skill < SHOCK_HARM:
                veto_next = SHOCK_WAIT
            elif skill > SHOCK_RECOVERY:
                veto_next = max(0,self.veto-1)
        rec = dict(world=t.start.world, actions=t.actions, hints=t.hints, primary=t.primary,
                   prediction_digest=digest(t.prediction.tolist()), raw_digest=digest(t.raw.tolist()),
                   alpha=t.alpha, gate=t.gate, weights=t.weights, loss=loss, raw_loss=raw_loss,
                   null=null, hard_loss=hard_loss,
                   regret=loss-min([loss,null]+[v for _,v,_ in candidate_losses if v is not None]),
                   candidates=candidate_losses, comparisons=comparisons,
                   credit_updates=len(updates), guard_updates=len(new_guard), veto_next=veto_next, **dict(t.work))
        entry = dict(start=t.start.payload(), terminal=actual.payload(), actions=t.actions, hints=t.hints, receipt=rec)
        raw = _json(entry)
        if self._bytes+len(raw)+65536 > MAX_CHECKPOINT_BYTES-1048576:
            raise ValueError("route journal byte cap")
        # No mutation before all validation and capacity checks finish.
        self.history.append(json.loads(raw))
        self._bytes += len(raw)
        self.worlds.add(t.start.world)
        self.events.update(t.start.events)
        self.rows += len(t.start.events)
        self.credit.update(updates)
        self.guard.update(new_guard)
        self.veto = veto_next
        self.pending = None
        return rec

    def state(self):
        return dict(credit=[[a,c,k,n,v] for (a,c,k),(n,v) in sorted(self.credit.items())],
                    guard=[[k,*v] for k,v in sorted(self.guard.items())], veto=self.veto,
                    worlds=len(self.worlds), rows=self.rows, events=len(self.events))

    def checkpoint(self):
        if self.pending is not None:
            raise ValueError("live route ticket")
        payload = dict(version=1, policy=self.policy, bank=json.loads(self.bank_blob),
                       journal=self.history, state_digest=digest(self.state()))
        h = digest(payload)
        blob = _json(dict(payload=payload,sha256=h))
        if len(blob)>MAX_CHECKPOINT_BYTES:
            raise ValueError("routing checkpoint cap")
        return blob,h


def restore(blob, *, expected_digest, bank_digest, frame_id, source_digest=None):
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:
        raise ValueError("routing checkpoint bytes")
    env=json.loads(blob,object_pairs_hook=_unique,
                   parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:
        raise ValueError("routing checkpoint envelope")
    p=env["payload"]
    if (type(p) is not dict or set(p)!={"version","policy","bank","journal","state_digest"}
            or type(p["version"]) is not int or p["version"]!=1
            or digest(p)!=expected_digest or env["sha256"]!=expected_digest
            or type(p["journal"]) is not list or len(p["journal"])>MAX_ROUTE_WORLDS):
        raise ValueError("routing checkpoint scope")
    m=CompositionalRouter(_json(p["bank"]),bank_digest=bank_digest,frame_id=frame_id,
                           source_digest=source_digest,policy=p["policy"])
    for entry in p["journal"]:
        if type(entry) is not dict or set(entry)!={"start","terminal","actions","hints","receipt"}:
            raise ValueError("routing replay entry")
        t=m.issue(Observation.read(entry["start"]),tuple(entry["actions"]),tuple(tuple(h) for h in entry["hints"]))
        m.observe(t,Observation.read(entry["terminal"]))
        if _json(m.history[-1])!=_json(entry):
            raise ValueError("routing replay receipt")
    if digest(m.state())!=p["state_digest"] or m.checkpoint()!=(blob,expected_digest):
        raise ValueError("routing replay mismatch")
    return m
