"""Opt-in source-only authority precondition for a qualified query adapter.

Never reads answer, target, role, candidate or geometry. Evaluates only
actual current Witness identities issued and bound by one LineageReader.
This is a declared provenance diagnostic, not execution or truth authority.
"""
import asyncio
import os
import threading
from dataclasses import dataclass
from itertools import combinations

from lineage import LineageReader,MAX_REFS,_critical
from witness_fabric import Witness

@dataclass(frozen=True,slots=True)
class SourceReview:
    status:str
    critical_origins:tuple[str,...]=()

def check_refs(reader,scope,refs,*,require_resilient=False):
    """Check all supplied refs, never silently drop one to find a pair.

    Cross-subject refs are legal source comparisons; this conveys no claim
    agreement or semantic connection between subjects. One synchronous owner.
    """
    if type(reader) is not SourceRefLineageReader:
        raise TypeError("expected exact source lineage reader")
    reader._check()
    if type(require_resilient) is not bool:
        raise TypeError("expected boolean policy")
    if type(scope) is not str or not scope or len(scope)>256:
        raise ValueError("invalid scope")
    if type(refs) is not tuple or not 2<=len(refs)<=MAX_REFS:
        return SourceReview("proof_limit")
    if any(type(x) is not Witness for x in refs):
        return SourceReview("invalid_ref")
    if len({x.event for x in refs})!=len(refs):
        return SourceReview("duplicate_ref")
    rows=[]
    for row in refs:
        if row.scope!=scope:
            return SourceReview("foreign_ref")
        issued=reader._ledger.events.get((scope,row.event))
        if issued is None or issued[1] is not row:
            return SourceReview("foreign_ref")
        if reader._current(scope,row.event) is not row:
            return SourceReview("stale_ref")
        link=reader._links.get((scope,row.event))
        if link is None or not link.roots:
            return SourceReview("missing_origins")
        if not reader._live(scope,link):
            return SourceReview("stale_parent")
        rows.append((row.group,link.roots))
    for (g,a),(h,b) in combinations(rows,2):
        if g==h or not a.isdisjoint(b):
            return SourceReview("dependent")
    critical=_critical(rows)
    if critical is None:return SourceReview("dependent")
    labels=tuple(sorted(critical))
    if labels:return SourceReview("resilience_failed" if require_resilient else "fragile",labels)
    return SourceReview("resilient")

class SourceRefLineageReader(LineageReader):
    """Explicit process/thread/task-bound source lease over original ingestion.

    No native or semantic query is exposed by this source-only gate.
    Closing revokes the whole lease; old review objects are diagnostic snapshots.
    """
    def __init__(self,backend):
        super().__init__(backend)
        self._process=os.getpid()
        self._thread=threading.current_thread()
        self._task=self._task_now()
        self._closed=False

    @staticmethod
    def _task_now():
        try:return asyncio.current_task()
        except RuntimeError:return None

    def _context(self):
        if (os.getpid()!=self._process or threading.current_thread() is not self._thread or
                self._task_now() is not self._task):
            raise RuntimeError("foreign source lease context")

    def _check(self):
        self._context()
        if self._closed:raise RuntimeError("closed source lease")
        super()._check()

    def close(self):
        self._context()
        self._closed=True

    def query(self,*args,**kwargs):
        self._check()
        raise RuntimeError("source-only lease cannot query")

    def check_refs(self,scope,refs,*,require_resilient=False):
        return check_refs(self,scope,refs,require_resilient=require_resilient)
