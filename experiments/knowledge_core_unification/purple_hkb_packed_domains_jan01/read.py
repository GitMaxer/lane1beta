"""Actual HKB fact-priority/hypothesis adapter for detached domain capabilities."""
import numpy as np
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route,recover
from ..purple_hkb_fast_tape_jan01.law import predict as global_predict
from .domains import slot,row_at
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
    if feature!=8 or gate is None:return stop("no_qualified_law")
    if not gate.current():return stop("stale_domain_gate")
    a=route(owner,req.first);b=route(owner,req.second)
    if a is None or b is None or not same(a.after,b.before):return stop("unqualified_prefix")
    if set(a.groups+b.groups).intersection(gate.tape._groups):return stop("source_group_overlap")
    try:cell=coordinates(a.row,b.row,req.target,owner.roles)
    except ValueError:return stop("unknown_chain")
    h=gate.state.handles[slot(cell)]
    if h is None or not h.current():return stop("domain_unqualified")
    recovered=recover(memory,req.second)
    if recovered is None or feature not in recovered[0]:return stop("unrecoverable_prefix")
    alpha=float(gate.state.model.predict(np.array([cell]))[0])
    if not np.isfinite(alpha)or not 0<=alpha<=1:return stop("law_outside_domain")
    p=np.asarray(recovered[0][feature][1]);q=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
    r=row_at(gate.state.table,h.i)
    return Result("hypothesis",feature,q,None,tuple(sorted(a.pins+b.pins)),r[6].hex(),r[5],alpha)
def actual_read(w,memory,gate,rule,block,truth,rule_truth):
    from collections import Counter
    history=HistoryIndex.issue(w.prefix);counts={k:Counter()for k in ("inside","outside","rule","negative")};errs={k:[]for k in ("inside","outside","rule")}
    from ..purple_hkb_deep_law_jan01.histories import request
    for i,s in enumerate(w.held):
        req=request(s);label="inside"if block.contains(s.cell)else"outside"
        r=predict(memory,req,8,gate,history);counts[label][r.status]+=1;assert not r.execution_permitted
        if r.status=="hypothesis":errs[label].append(float(np.max(np.abs(np.array(r.weights)-truth[i]))))
        rr=global_predict(memory,req,17,rule,history);counts["rule"][rr.status]+=1;assert not rr.execution_permitted
        if rr.status=="hypothesis":errs["rule"].append(float(np.max(np.abs(np.array(rr.weights)-rule_truth[i]))))
        for f in (27,35):
            neg=predict(memory,req,f,gate,history);counts["negative"][neg.status]+=1;assert neg.weights is None and not neg.execution_permitted
    return {k:dict(statuses=dict(v),near_exact=sum(x<1e-6 for x in errs.get(k,[])),max_error=max(errs[k])if errs.get(k)else None)for k,v in counts.items()}
