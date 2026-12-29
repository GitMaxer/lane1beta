"""Online operator induction from unpaired chunks of transcribed speech.

Only certified updates survive a session. No transcript, pending observation
or horizon setting is serialized with the organism.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import torch

from .operator_memory import _observation, _update, require_operator_learning
from .reciprocal import MIN_KEY

MAX_DELAY = 8
MAX_CHARS = 256


@dataclass(frozen=True)
class _Trace:
    at: int
    span: list[int]
    projection: torch.Tensor
    blocked: bool = False


@dataclass
class _Session:
    delay: int
    pending: dict[int, _Trace] = field(default_factory=dict)
    clock: int = 0
    partial: str = ""
    overflow: bool = False

    def close_unit(self, core, delimiter, memory):
        utterance = self.partial.strip()
        too_long = self.overflow
        self.partial, self.overflow = "", False
        if not utterance and not too_long:
            return memory, None
        self.clock += 1
        expired = [t.at for t in self.pending.values() if self.clock-t.at > self.delay]
        self.pending = {k:t for k,t in self.pending.items() if self.clock-t.at <= self.delay}
        report = dict(at=self.clock, expired=expired)
        if too_long or delimiter == "?":
            return memory, dict(report, status="overflow" if too_long else "question")
        ids = core.encode_text(utterance)
        report["ids"] = ids
        reading = _observation(core, ids)
        if reading is None:
            return memory, dict(report, status="ignored")
        head, span, projection = reading
        report.update(head=head, span=span)
        last = self.pending.pop(head, None)
        if last is None:
            self.pending[head] = _Trace(self.clock, span, projection)
            return memory, dict(report, status="pending")
        report.update(previous=last.at, delay=self.clock-last.at)
        if bool(last.span) == bool(span):
            # Two rival descriptions or two bare facts. Do not select one
            # by recency. Quarantine until the counterpart arrives or expires.
            self.pending[head] = replace(last, blocked=True)
            return memory, dict(report, status="conflict")
        if last.blocked:
            return memory, dict(report, status="discarded")
        agreement = float(last.projection.to(projection) @ projection)
        report.update(agreement=agreement, fact_first=bool(span))
        if abs(agreement) < MIN_KEY:
            return memory, dict(report, status="ambiguous")
        state, changes = _update(memory, span or last.span, math.copysign(1., agreement))
        return state, dict(report, status="updated", changes=changes)


def feed_text(session, core, chunk, final, memory):
    """Common bounded incremental segmentation for both learners."""
    events = []
    for char in chunk:
        if char in ".!?\n":
            memory, event = session.close_unit(core, char, memory)
            if event:
                events.append(event)
        elif not session.overflow and (session.partial or not char.isspace()):
            if len(session.partial) == MAX_CHARS:
                session.partial, session.overflow = "", True
            else:
                session.partial += char
    if final:
        memory, event = session.close_unit(core, "", memory)
        if event:
            events.append(event)
    return memory, events


@torch.no_grad()
def observe_stream(core, chunk, *, final=False, max_delay=MAX_DELAY):
    """Feed text, including partial words. No externally aligned examples.

    A completed unit advances time even if unusable. Each observation can
    support one update at most. Commit on success for the whole chunk.
    """
    require_operator_learning(core)
    if not isinstance(chunk, str) or type(final) is not bool:
        raise TypeError("Expected text and a boolean final flag")
    if type(max_delay) is not int or not 1 <= max_delay <= MAX_DELAY:
        raise ValueError("Invalid operator stream horizon")
    live = getattr(core, "external_operator_stream", None)
    if live is not None and (not isinstance(live, _Session) or live.delay != max_delay):
        raise ValueError("Finish the current stream before changing its horizon")
    session = replace(live, pending=live.pending.copy()) if live else _Session(max_delay)
    before = getattr(core, "operator_memory", None)
    memory, events = feed_text(session, core, chunk, final, before)
    if final:
        vars(core).pop("external_operator_stream", None)
    else:
        core.external_operator_stream = session
    if memory is not before:
        core.operator_memory = memory
    return dict(events=events, clock=session.clock, final=final,
                unmatched=[t.at for t in session.pending.values()] if final else [])
