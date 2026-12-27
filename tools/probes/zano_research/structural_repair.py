"""Wave 34: budgeted group repair, exact nonnegative-loss screening.

Research-only immutable proposals. Never installs a native graph or clears
live eligibility. Each charged episode pair is a source ON/OFF evaluation,
not an ATP or wall-time unit. Evaluator must be deterministic and replay
each episode independently of its batch/window.
"""
from dataclasses import dataclass
import math
import numpy as np
from .causal_genome import Genome,_response


@dataclass(frozen=True,order=True)
class Edit:
    source: int
    slot: int
    target: int


@dataclass(frozen=True)
class Trial:
    group: tuple
    status: str
    pairs: int
    effect_bound: float
    sham_bound: float
    traffic_bound: float


@dataclass(frozen=True)
class GroupReceipt:
    accepted: bool
    reason: str
    before: Genome
    after: Genome | None
    group: tuple
    pairs_used: int
    pair_budget: int
    trials: tuple
    train_baseline: float | None
    train_candidate: float | None
    validation_baseline: float | None
    validation_candidate: float | None


def group_proposal(genome,group):
    """Simultaneous slot changes. Preserve existing duplicate-slot semantics,
    but never introduce a new duplicate destination in a changed active row."""
    group=tuple(group)
    if not isinstance(genome,Genome) or not 1<=len(group)<=3 or any(not isinstance(e,Edit) for e in group):
        raise ValueError("group configuration")
    if len({(e.source,e.slot) for e in group})!=len(group):
        raise ValueError("slot edited twice")
    t=[list(r) for r in genome.targets]; g=[list(r) for r in genome.generations]
    for e in group:
        genome.identity(e.source,e.slot)
        if (type(e.target) is not int or not 0<=e.target<len(t) or
                genome.protected[e.source][e.slot] or genome.weights[e.source][e.slot]==0
                or e.target==t[e.source][e.slot]):
            raise ValueError("invalid or protected edit")
        t[e.source][e.slot]=e.target
        g[e.source][e.slot]+=1
    for e in group:
        if sum(j==e.target and w>0 for j,w in zip(t[e.source],genome.weights[e.source]))!=1:
            raise ValueError("new active duplicate")
    return Genome(t,genome.weights,g,genome.protected)


def apply_shadow(current,receipt):
    """Compare full immutable before-image; no native side effects."""
    if not receipt.accepted or receipt.after is None or current!=receipt.before:
        raise ValueError("rejected or stale receipt")
    if group_proposal(current,receipt.group)!=receipt.after:
        raise ValueError("receipt geometry mismatch")
    return receipt.after


def rollback_shadow(current,receipt):
    if not receipt.accepted or receipt.after is None or current!=receipt.after:
        raise ValueError("stale rollback")
    if group_proposal(receipt.before,receipt.group)!=current:
        raise ValueError("receipt geometry mismatch")
    return receipt.before


def plan_groups(genome,groups,train_ids,validation_ids,reference_train,
                reference_validation,evaluate,*,pair_budget,chunk_size=4,
                enabled=False,screen=True,min_gain=.1,min_margin=.05,
                sham_tolerance=1e-10,max_traffic_ratio=1.10):
    """Exact (up to conservative FP64 comparison slack) screening of a
    finite predeclared candidate set. Partial nonnegative sums are lower
    bounds on complete sums. Preserve all potential winner/ambiguity
    candidates; no proposal if budget cannot complete the search.
    Validation evaluates only the selected complete train winner.
    """
    if (not isinstance(genome,Genome) or type(enabled) is not bool or type(screen) is not bool
            or type(pair_budget) is not int or pair_budget<0 or type(chunk_size) is not int or chunk_size<1
            or not math.isfinite(min_gain) or not 0<min_gain<=1
            or not math.isfinite(min_margin) or not 0<=min_margin<=1
            or not math.isfinite(sham_tolerance) or sham_tolerance<0
            or not math.isfinite(max_traffic_ratio) or not 1<=max_traffic_ratio<=2):
        raise ValueError("group planner configuration")
    used=0; trials=[]; base=None
    def receipt(reason,group=(),after=None,train=None,vb=None,vc=None):
        return GroupReceipt(after is not None,reason,genome,after,group,used,pair_budget,
                            tuple(trials),None if base is None else base[0]/len(ti),
                            None if train is None else train[0]/len(ti),
                            None if vb is None else vb[0]/len(vi),
                            None if vc is None else vc[0]/len(vi))
    if not enabled:
        return receipt("disabled")
    ti,vi=tuple(train_ids),tuple(validation_ids)
    if (min(len(ti),len(vi))<4 or any(type(i) is not int or i<0 for i in ti+vi)
            or len(set(ti+vi))!=len(ti+vi)):
        raise ValueError("disjoint episode IDs")
    # Canonicalize within groups, but preserve predeclared trial order.
    # No hidden truncation, duplicate or invalid candidate calls.
    gs=[]; proposals={}
    for raw in groups:
        raw=tuple(raw)
        if any(not isinstance(e,Edit) for e in raw):
            raise ValueError("group edits")
        g=tuple(sorted(raw))
        if g in proposals:
            raise ValueError("duplicate candidate group")
        proposals[g]=group_proposal(genome,g)
        gs.append(g)
        if len(gs)>256:
            raise ValueError("candidate count")
    if not gs: raise ValueError("empty candidate set")
    rt=_response(reference_train,ti); rv=_response(reference_validation,vi,width=rt[0].shape[1])

    def evaluate_rows(g,ids,target,start,stop):
        nonlocal used
        k=stop-start
        if used+k>pair_budget: raise RuntimeError("unreserved pair budget")
        used+=k
        on,off,cost=_response(evaluate(g,ids[start:stop]),ids[start:stop],width=target[0].shape[1])
        ron,roff,_=target
        err=(on-off)-(ron[start:stop]-roff[start:stop])
        return (np.mean(err**2,axis=1).tolist(),
                np.mean((off-roff[start:stop])**2,axis=1).tolist(),
                cost.tolist())

    def sums(rows):
        return tuple(math.fsum(v) for v in rows)

    def above(a,b):
        # Conservative; don't prune a numerical near-tie.
        return a>b+1e-12*max(1.,abs(b))

    def feasible(s,b,n):
        return s[1]<=b[1]+sham_tolerance*n and s[2]<=b[2]*max_traffic_ratio+1e-12*n

    if pair_budget<len(ti):
        return receipt("budget_exhausted")
    base=sums(evaluate_rows(genome,ti,rt,0,len(ti)))
    if base[0]/len(ti)<=1e-12:
        return receipt("no_measurable_defect")
    # Reserve both full validation arms before screening. No training
    # search will consume their allocation or use validation to race.
    reserve=2*len(vi)
    complete=[]
    incumbent=None
    for group in gs:
        rows=[[],[],[]]
        partial=(0.,0.,0.)
        consumed=0
        status="complete"
        for start in range(0,len(ti),chunk_size):
            stop=min(start+chunk_size,len(ti)); count=stop-start
            if used+count+reserve>pair_budget:
                trials.append(Trial(group,"budget_exhausted",consumed,*partial))
                return receipt("budget_exhausted")
            values=evaluate_rows(proposals[group],ti,rt,start,stop)
            consumed+=count
            for row,part in zip(rows,values): row.extend(part)
            partial=sums(rows)
            if screen and stop<len(ti):
                # Any admissible winner has effect <= baseline*(1-min_gain).
                # A feasible candidate within min_margin of it must remain.
                # Incumbent only tightens this threshold, never loosens it.
                cap=base[0]*(1-min_gain)
                if incumbent is not None: cap=min(cap,incumbent)
                if (above(partial[1],base[1]+sham_tolerance*len(ti)) or
                        above(partial[2],base[2]*max_traffic_ratio+1e-12*len(ti))):
                    status="pruned_sham_or_traffic"; break
                if above(partial[0],cap+base[0]*min_margin):
                    status="pruned_effect_bound"; break
        if status=="complete":
            if feasible(partial,base,len(ti)):
                complete.append((partial,group))
                incumbent=partial[0] if incumbent is None else min(incumbent,partial[0])
            else: status="complete_infeasible"
        trials.append(Trial(group,status,consumed,*partial))
    if not complete:
        return receipt("no_admissible_candidate")
    ranked=sorted(complete,key=lambda a:(a[0][0],a[1]))
    best,group=ranked[0]
    if (base[0]-best[0])/base[0]<min_gain:
        return receipt("no_admissible_candidate",group,train=best)
    if len(ranked)>1 and (ranked[1][0][0]-best[0])/base[0]<min_margin:
        return receipt("ambiguous_group",group,train=best)
    vb=sums(evaluate_rows(genome,vi,rv,0,len(vi)))
    vc=sums(evaluate_rows(proposals[group],vi,rv,0,len(vi)))
    if vb[0]/len(vi)<=1e-12:
        return receipt("no_validation_defect",group,train=best,vb=vb,vc=vc)
    if not feasible(vc,vb,len(vi)):
        return receipt("validation_sham_or_traffic_veto",group,train=best,vb=vb,vc=vc)
    if (vb[0]-vc[0])/vb[0]<min_gain:
        return receipt("validation_effect_veto",group,train=best,vb=vb,vc=vc)
    return receipt("accepted",group,proposals[group],best,vb,vc)
