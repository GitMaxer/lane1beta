"""An opt-in, branch-local companion for active_causality. No runtime writes."""

from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..active_causality.learner import Verdict
from ..active_causality.model import TOLERANCE
from ..active_causality.observations import Receipt, Request
from ..discovery import frozen
from .automaton import MAX_STATES, Belief, Induction, induce
from .effects import compatible, confirm, covers, discover


@dataclass(frozen=True)
class Interaction:
    actions: tuple[int, ...]
    receipt: Receipt


def check_actions(actions, controls):
    if (
        type(actions) is not tuple
        or not actions
        or any(type(a) is not int or not 0 <= a < controls for a in actions)
    ):
        raise ValueError("expected a nonempty tuple of acknowledged control IDs")


@dataclass(frozen=True)
class Probe:
    forward: tuple[int, ...]
    back: tuple[int, ...]


class Recovery:
    """Learn a bank and a recurrence, then independently qualify them once.

    A history belongs to one previously verified port and one visible branch.
    Commands since its previous reading must be supplied in execution order.
    Use predict() then observe() even on rounds where the forecast abstains.
    """

    @classmethod
    def after_suspension(cls, monitor, history, *, controls):
        """Use a suspended snapshot, with new evidence collected after its retest."""
        if monitor.pending is not None or not history:
            raise ValueError("complete retest before opening a fresh history")
        q = history[0].receipt.request
        if monitor._address(q) not in monitor.suspended:
            raise ValueError("the requested branch is not suspended")
        return cls(
            monitor.decisions[q.port],
            history,
            controls=controls,
            previous=monitor.groups,
        )

    def __init__(
        self, prior, history, *, controls, previous=(), limit=MAX_STATES, horizon=6
    ):
        if (
            not isinstance(prior, Verdict)
            or prior.status != "verified"
            or prior.proposal is None
            or not history
        ):
            raise ValueError("verified prior and training history required")
        if type(controls) is not int or not 1 <= controls <= 4:
            raise ValueError("expected one to four controls")
        self.prior = prior
        self.controls = controls
        self._groups = set(previous)
        self._seen = set()
        self.pending = None
        self.last_effect = None
        first = history[0].receipt.request
        self.port = first.port
        law = prior.proposal.law(first.condition)
        self.bank = (law,)
        rows = self._consume(history)
        self.bank, status = discover(law, [(x, y) for _, x, y in rows])
        self.trace = tuple(
            (actions, compatible(self.bank, x, y)) for actions, x, y in rows
        )
        self.induction = (
            induce(self.trace, controls, len(self.bank), limit=limit, horizon=horizon)
            if status == "candidate"
            else Induction((), 0, status)
        )
        self.status = self.induction.status
        self._belief = None
        self.review_counts = ()
        self.journal = []
        self._changes = deque(maxlen=16)

    @property
    def execution_permitted(self):
        return False

    @property
    def states(self):
        return len(self.induction.models[0].outputs) if self.induction.models else 0

    @property
    def resyncs(self):
        return self._belief.resyncs if self._belief is not None else 0

    @property
    def possibilities(self):
        return frozenset(self._belief.states) if self._belief else frozenset()

    def _check(self, q):
        if (
            not isinstance(q, Request)
            or q.port != self.port
            or self.prior.proposal.law(q.condition) is not self.bank[0]
        ):
            raise ValueError("different port or visible branch")

    def _consume(self, interactions):
        rows, inputs, groups = [], set(), set()
        for item in interactions:
            r = item.receipt
            check_actions(item.actions, self.controls)
            if (
                not isinstance(r, Receipt)
                or r.group in self._groups
                or r.group in groups
            ):
                raise ValueError("new paired observation required")
            q = r.request
            self._check(q)
            key = q.state.tobytes()
            if key in self._seen or not covers(self.bank[0], q.state):
                raise ValueError("overlapping or unrepresented calibration state")
            groups.add(r.group)
            inputs.add(key)
            rows.append((item.actions, q.state, r.estimate()[0]))
        self._groups.update(groups)
        self._seen.update(inputs)
        return rows

    def review(self, interactions):
        if self.status != "candidate" or self.pending is not None or self.journal:
            raise ValueError("only a fresh candidate can undergo review")
        rows = self._consume(interactions)
        belief = Belief(self.induction.models)
        assigned = [[] for _ in self.bank]
        for actions, x, y in rows:
            effect = belief.advance(actions)
            mask = compatible(self.bank, x, y)
            if not mask or not belief.observe(mask):
                self.status = "failed_review"
                return self
            if effect is not None and y is not None:
                assigned[effect].append((x, y))
        self.review_counts = tuple(map(len, assigned))
        for law, results in zip(self.bank, assigned, strict=True):
            self.status = confirm(law, results)
            if self.status != "verified":
                return self
        belief.eligible = {i for i, _ in belief.states}
        self._belief = belief
        return self

    def predict(self, actions, q):
        if self.pending is not None:
            raise ValueError("receipt still pending")
        check_actions(actions, self.controls)
        self._check(q)
        self.pending = q
        self.last_effect = None
        if self.status != "verified":
            return None
        index = self._belief.advance(actions)
        if index is None or not covers(self.bank[0], q.state):
            return None
        self.last_effect = index
        return frozen(self.bank[index].apply(q.state))

    def observe(self, r):
        if (
            self.pending is None
            or not isinstance(r, Receipt)
            or r.request.key != self.pending.key
            or r.group in self._groups
        ):
            raise ValueError("expected a fresh receipt for the outstanding request")
        self._groups.add(r.group)
        self.pending = None
        value = r.estimate()[0]
        if self.status != "verified":
            event = "unavailable"
        elif value is None:
            event = "no_quorum"
        elif not covers(self.bank[0], r.request.state):
            event = "outside_chart"
        else:
            mask = compatible(self.bank, r.request.state, value)
            if not mask or not mask & self._reachable():
                self.status = event = "unknown_effect"
                self._belief.states.clear()
            elif not self._belief.observe(mask):
                event = "resync"
            else:
                event = "ambiguous" if self.last_effect is None else "consistent"
            if event in ("resync", "consistent", "ambiguous"):
                self._changes.append(event == "resync")
                if sum(self._changes) >= 5:
                    self.status = event = "unstable"
                    self._belief.states.clear()
        self.journal.append((r.group, self.last_effect, event))
        return event

    def _reachable(self):
        mask = 0
        for idx in self._belief.eligible:
            for i in self.induction.models[idx].outputs:
                mask |= 1 << i
        return mask

    def diagnostic(self, q):
        """Suggest a separating round trip. This never performs any actions.

        Only for a sandbox where intermediate probes consume separate specimens.
        The return certificate is relative to the learned transitions.
        """
        self._check(q)
        if (
            self.pending is not None
            or self.status != "verified"
            or len(self.possibilities) < 2
            or not covers(self.bank[0], q.state)
        ):
            return None
        models = self.induction.models
        predictions = [law.apply(q.state) for law in self.bank]
        # Distinguish all current possibilities with one observation. Require
        # identity on ALL states, even ones no longer in the belief set.
        for n in range(2, 6):
            for word in product(range(self.controls), repeat=n):
                if not all(
                    m.advance(s, word) == s
                    for m in models
                    for s in range(len(m.outputs))
                ):
                    continue
                for k in range(1, n):
                    destinations = [
                        models[i].outputs[models[i].advance(s, word[:k])]
                        for i, s in self.possibilities
                    ]
                    if all(
                        np.linalg.norm(predictions[a] - predictions[b]) > 2 * TOLERANCE
                        for j, a in enumerate(destinations)
                        for b in destinations[:j]
                    ):
                        return Probe(word[:k], word[k:])
        return None

    def acknowledge(self, commands):
        """Propagate a confirmed command-only segment, e.g. a probe's return leg."""
        check_actions(commands, self.controls)
        if self.pending is not None:
            raise ValueError("receipt still pending")
        if self.status == "verified":
            self._belief.advance(commands)

    def project(self, actions, q):
        """Counterfactual prediction without moving the live belief or queuing feedback."""
        check_actions(actions, self.controls)
        self._check(q)
        if self.pending is not None:
            raise ValueError("receipt still pending")
        if self.status != "verified" or not covers(self.bank[0], q.state):
            return None
        models = self.induction.models
        labels = {
            models[i].outputs[models[i].advance(s, actions)]
            for i, s in self.possibilities
        }
        if len(labels) != 1:
            return None
        return frozen(self.bank[labels.pop()].apply(q.state))
