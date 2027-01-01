"""Actual target-only HKB read, source prior never supplies source Pins."""
import numpy as np
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route,recover
from ..purple_hkb_packed_domains_jan01.domains import slot
from .gate import row_at
def predict(memory,req,feature,gate,history):
    owner=memory.owner
    def stop(status):return Result(status,feature)
    if not memory.current()or not memory.content_current():return stop("stale_memory")
    if len(req.target)!=7 or req.target[3]not in SCHEMA or SCHEMA[req.target[3]]!=(req.target[4],req.target[6]):return stop("unknown_role_or_relation")
    exact=recover(memory,req.target)
    if exact is not None and feature in exact[0]:
        level,p=exact[0][feature];return Result("observed_fact",feature,p,level,exact[1])
    if not history.current()or history.owner is not owner:return stop("stale_exception_index")
    if req.target in history.targets or history.overflow:return stop("revoked_disputed_or_unknown_exception")
    current=factual(owner,_probe(req.target))
    if current.evidence.status not in ("unknown","ungrounded")and current.evidence.pins:return stop("target_not_qualified")
    if feature!=8 or gate is None:return stop("no_qualified_target_law")
    if not gate.current():return stop("stale_target_or_guard")
    a=route(owner,req.first);b=route(owner,req.second)
    if a is None or b is None or not same(a.after,b.before):return stop("unqualified_prefix")
    try:cell=coordinates(a.row,b.row,req.target,owner.roles)
    except ValueError:return stop("unknown_chain")
    h=gate.state.handles[slot(cell)]
    if h is None or not h.current():return stop("target_domain_unqualified")
    r=row_at(gate.state.table,h.i);training=(gate.tape,gate.guard)+gate.state.library.source_tapes(r[1])
    if any(set(a.groups+b.groups).intersection(t._groups)for t in training):return stop("source_group_overlap")
    recovered=recover(memory,req.second)
    if recovered is None or feature not in recovered[0]:return stop("unrecoverable_prefix")
    alpha=gate.alpha(cell)
    if not np.isfinite(alpha)or not 0<=alpha<=1:return stop("law_outside_domain")
    val=np.asarray(recovered[0][feature][1]);q=tuple(map(float,(1-alpha)*val+alpha*np.roll(val,1)))
    # target domain proof only; structural prior proof never masquerades
    # as a factual source Pin.
    return Result("hypothesis",feature,q,None,tuple(sorted(a.pins+b.pins)),r[8].hex(),r[7],alpha)
