"""Wave69 read-only native direct-FF gain and comparator receipts.

The actuator is intentionally not a durable policy: no weight, threshold,
inhibitory gate, target token, decoder score or RNG is changed by this module.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from collections import Counter
import math

_SCOPE = ContextVar("wave69_threshold_recall", default=None)
MODES = ("observe", "proximal_15", "uniform_15")
MAX_GAIN = 0.15
GAP_MV = 8.0
ENERGY_FLOOR = 0.65


def current_threshold_scope():
    return _SCOPE.get()


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _readonly(core):
    return (getattr(core, "_evaluation_depth", 0) > 0
            and not core.learning_enabled and not core.life.learning_enabled)


def gain_fraction(mode, gap, *, refractory_open, metabolic_open, awake, energy, positive_input):
    """Scalar policy for independent unit checks. Gap is a PRE-step proxy."""
    if mode not in MODES or not math.isfinite(gap) or not math.isfinite(energy):
        raise ValueError("Invalid Wave69 gain request")
    if mode == "observe" or not (awake and refractory_open and metabolic_open
                                  and energy >= ENERGY_FLOOR and positive_input):
        return 0.
    if mode == "uniform_15":
        return MAX_GAIN
    return MAX_GAIN * (1.-gap/GAP_MV) if 0. <= gap < GAP_MV else 0.


class _ThresholdScope:
    def __init__(self, core, mode, max_rows, max_cells, cue_plan):
        self.core, self.mode, self.max_rows, self.max_cells = core, mode, max_rows, max_cells
        self.columns = {}
        self.pools = {}
        self.pending = {}
        self.cue_plan = cue_plan
        self.cue_pending = {}
        self.rows = []
        self.cells = 0
        for cid, col in enumerate(core.moe_cortex.columns):
            _require(id(col) not in self.columns and id(col.pyr) not in self.pools,
                     "Wave69 aliased native column/pool")
            self.columns[id(col)] = (cid, col)
            self.pools[id(col.pyr)] = (cid, col.pyr)
        _require(bool(self.columns), "Wave69 requires native columns")


@contextmanager
def threshold_scope(core, mode, *, max_rows=4096, max_cells=524288, cue_plan=None):
    from .replay_excitability import CUE_MODES, ReplayCuePlan
    from .cue_dendritic import DENDRITIC_MODES
    from .replay_origin_cue import ORIGIN_MODES
    _require(_SCOPE.get() is None and _readonly(core) and mode in (*MODES,*CUE_MODES,*DENDRITIC_MODES,*ORIGIN_MODES)
             and type(max_rows) is int and 1 <= max_rows <= 65536
             and type(max_cells) is int and 1 <= max_cells <= 2097152,
             "Wave69 requires exclusive read-only owner and bounded receipt budget")
    _require((mode not in (*CUE_MODES,*DENDRITIC_MODES,*ORIGIN_MODES) or cue_plan is not None)
             and (cue_plan is None or (isinstance(cue_plan,ReplayCuePlan) and cue_plan.core is core
                                       and mode in ("observe",*CUE_MODES,*(DENDRITIC_MODES if cue_plan.dendritic else ()),
                                                    *(ORIGIN_MODES if cue_plan.origin_plan is not None else ())))),
             "Wave74 requires same-owner certified support")
    scope = _ThresholdScope(core, mode, max_rows, max_cells, cue_plan)
    token = _SCOPE.set(scope)
    try:
        yield scope
        _require(not scope.pending and not scope.cue_pending, "Wave69 unclosed native comparator receipt")
    finally:
        _SCOPE.reset(token)


def _values(x):
    return x.detach().reshape(-1).cpu().tolist()


def _gate(scope, pyr, direct):
    import torch
    gap = pyr.theta - pyr.v_s
    energy = pyr.energy
    _require(gap.shape == direct.shape == energy.shape == pyr.refr.shape
             and bool(torch.isfinite(direct).all() and torch.isfinite(gap).all()
                      and torch.isfinite(energy).all()) and not bool((direct < 0).any()),
             "Wave69 invalid native FF/physiology geometry")
    down = (pyr.down_phase_mask if getattr(pyr, "enable_elif_metabolic_gate", False)
            and hasattr(pyr, "down_phase_mask") else torch.zeros_like(gap, dtype=torch.bool))
    _require(down.shape == gap.shape, "Wave69 mismatched metabolic gate")
    eligible = (direct > 0) & (pyr.refr <= 0) & (~down) & (energy >= ENERGY_FLOOR)
    proximal = (gap >= 0) & (gap < GAP_MV)
    if scope.mode == "observe" or scope.cue_plan is not None or not scope.core.chemistry.is_awake:
        fractions = torch.zeros_like(direct)
    elif scope.mode == "uniform_15":
        fractions = torch.where(eligible, torch.full_like(direct, MAX_GAIN), torch.zeros_like(direct))
    else:
        fractions = torch.where(eligible & proximal, MAX_GAIN*(1.-gap/GAP_MV), 0.).to(direct.dtype)
    return gap, eligible, proximal, fractions


def start_ff(column, direct, *, exclusive, x=None, gate=None, raw=None):
    """Actual direct AMPA before background/tree/recurrence/chemistry attenuation."""
    scope = _SCOPE.get()
    if scope is None or id(column) not in scope.columns:
        return direct
    import torch
    cid, owner = scope.columns[id(column)]
    pyr = column.pyr
    _require(owner is column and _readonly(scope.core) and exclusive
             and cid not in scope.pending and len(scope.rows)<scope.max_rows
             and scope.cells + direct.numel() <= scope.max_cells,
             "Wave69 incompatible native FF path or exhausted receipt budget")
    with torch.no_grad():
        gap, eligible, proximal, fractions = _gate(scope, pyr, direct)
        # Exact identity in observe/zero-dose; preserve native arithmetic.
        applied = direct if not bool(fractions.count_nonzero()) else direct * (1.+fractions)
        _require(bool(torch.isfinite(applied).all()) and bool((applied >= direct).all())
                 and bool((applied <= direct*(1.+MAX_GAIN)).all())
                 and not bool(((direct == 0) & (applied != 0)).any()),
                 "Wave69 native conductance bound violated")
        row={"column_id":cid,"tick":int(scope.core.chemistry.tick),
             "mode":scope.mode,"phase":scope.core.chemistry.phase,
             "shape":list(direct.shape),"stock_direct":_values(direct),"applied_direct":_values(applied),
             "pre_gap_proxy":_values(gap),"eligible":_values(eligible),"proximal":_values(proximal),
             "gain_fraction":_values(fractions),"added_l1":float((applied.double()-direct.double()).sum()),
             "stock_l1":float(direct.double().sum()),"gain_cells":int((applied!=direct).sum())}
    if scope.cue_plan is not None:
        share,receipt=scope.cue_plan.signal(column,x,gate,raw,direct)
        pre_v_d=pyr.v_d.detach().clone() if scope.cue_plan.dendritic else None
        scope.cue_pending[cid]=(share,direct.detach(),receipt,pre_v_d)
    scope.pending[cid]=row
    scope.cells+=direct.numel()
    return applied


def record_basal(column, basal, nmda, gaba):
    scope=_SCOPE.get()
    if scope is None or id(column) not in scope.columns:
        return
    cid,_=scope.columns[id(column)]
    row=scope.pending.get(cid)
    _require(row is not None and "basal" not in row and _readonly(scope.core), "Wave69 unpaired basal conductance")
    row.update(basal=_values(basal),nmda=_values(nmda),gaba=_values(gaba))


def modulate_threshold(pyr, threshold):
    """Wave74: actual native effective threshold, never membrane/spike injection."""
    scope=_SCOPE.get()
    if scope is None or scope.cue_plan is None or id(pyr) not in scope.pools:
        return threshold
    import torch
    from .replay_excitability import threshold_proposal,apply_proposal
    cid,owner=scope.pools[id(pyr)]
    row=scope.pending.get(cid)
    cue=scope.cue_pending.get(cid)
    _require(owner is pyr and row is not None and cue is not None and "basal" in row
             and "cue" not in row and _readonly(scope.core)
             and int(scope.core.chemistry.tick)==row["tick"],
             "Wave74 unpaired live cue threshold")
    share,direct,evidence,pre_v_d=cue
    with torch.no_grad():
        energy=pyr.energy
        down=(pyr.down_phase_mask if getattr(pyr,"enable_elif_metabolic_gate",False)
              else torch.zeros_like(pyr.refr,dtype=torch.bool))
        _require(threshold.shape==energy.shape==down.shape==pyr.refr.shape==share.shape
                 and bool(torch.isfinite(energy).all() and torch.isfinite(pyr.refr).all()),
                 "Wave74 mismatched metabolic geometry")
        eligible=(direct>0)&(energy>=ENERGY_FLOOR)&(pyr.refr<=0)&(~down)
        if not scope.core.chemistry.is_awake:
            eligible=torch.zeros_like(eligible)
        from .cue_dendritic import DENDRITIC_MODES,MAX_DENDRITIC_MV,proposals
        from .replay_origin_cue import ORIGIN_MODES,MAX_ORIGIN_MV,proposals as origin_proposals
        extra={}
        episode_share=evidence.pop("_episode_share",None)
        if episode_share is not None:
            origin_candidates,origin_info=origin_proposals(episode_share,direct,eligible)
            extra["origin"]={**evidence.pop("origin_evidence"),"episode_count":episode_share.shape[1],
                **{k:_values(v) for k,v in origin_info.items()},
                "candidates":{k:_values(v) for k,v in origin_candidates.items()}}
        if scope.mode in DENDRITIC_MODES or (scope.mode=="observe" and scope.cue_plan.dendritic):
            rest=float(pyr.cfg.e_l)
            candidates,h,transfer=proposals(share,direct,eligible,pre_v_d,rest)
            base=candidates["cue_instant"]
            extra["dendritic"]={"pre_v_d":_values(pre_v_d),"rest_mv":rest,"history_gate":_values(h),
                "candidates":{k:_values(v) for k,v in candidates.items()},"reallocated_l1_mv":float(transfer.sum())}
        if scope.mode in ORIGIN_MODES:
            requested=origin_candidates[scope.mode]
            local=origin_candidates["cue_origin_pool" if scope.mode=="cue_origin_pool" else "cue_origin_compete"]
            live=eligible&(direct>0)
            applied,delta=apply_proposal(threshold,requested,max_shift=MAX_ORIGIN_MV)
        elif scope.mode in DENDRITIC_MODES:
            requested=candidates[scope.mode]
            local=base
            live=eligible&(direct>0)
            applied,delta=apply_proposal(threshold,requested,max_shift=MAX_DENDRITIC_MV)
        else:
            requested,local,live=threshold_proposal(scope.mode,share,direct,eligible)
            applied,delta=apply_proposal(threshold,requested)
        row["cue"]={**evidence,**extra,"support_share":_values(share),"eligible":_values(live),
                    "stock_theta":_values(threshold),"local_nominal":_values(local),
                    "requested":_values(requested),"delta_mv":_values(delta),
                    "nominal_local_l1_mv":float(local.sum()),"requested_l1_mv":float(requested.sum()),
                    "actual_l1_mv":float(delta.sum()),"modulated_cells":int(delta.count_nonzero())}
    del scope.cue_pending[cid]
    return applied


def before_comparator(pyr, membrane, threshold):
    """Read the exact hard comparator inputs before down-phase or reset."""
    scope=_SCOPE.get()
    if scope is None or id(pyr) not in scope.pools:
        return
    import torch
    cid,owner=scope.pools[id(pyr)]
    row=scope.pending.get(cid)
    _require(owner is pyr and _readonly(scope.core) and row is not None and "basal" in row
             and "supra" not in row and int(scope.core.chemistry.tick)==row["tick"]
             and membrane.shape==threshold.shape==pyr.refr.shape
             and list(membrane.shape)==row["shape"], "Wave69 unmatched native comparator")
    with torch.no_grad():
        _require(bool(torch.isfinite(membrane).all() and torch.isfinite(threshold).all()
                      and torch.isfinite(pyr.refr).all()), "Wave69 nonfinite comparator")
        row.update(v_d=_values(pyr.v_d),v_a=_values(pyr.v_a),
                   v_s=_values(membrane),theta=_values(threshold),
                   margin_mv=_values(membrane.double()-threshold.double()),
                   supra=_values(membrane>threshold),refr_open=_values(pyr.refr<=0))


def after_comparator(pyr, spike):
    """Read the ACTUAL emitted native mask after metabolic latch, pre-reset."""
    scope=_SCOPE.get()
    if scope is None or id(pyr) not in scope.pools:
        return
    import torch
    cid,owner=scope.pools[id(pyr)]
    row=scope.pending.get(cid)
    _require(owner is pyr and _readonly(scope.core) and row is not None and "supra" in row
             and list(spike.shape)==row["shape"], "Wave69 unmatched spike receipt")
    down=(pyr.down_phase_mask if getattr(pyr,"enable_elif_metabolic_gate",False)
          else torch.zeros_like(spike,dtype=torch.bool))
    _require(bool(((spike==0)|(spike==1)).all()) and down.shape==spike.shape,
             "Wave69 nonbinary native event")
    row.update(down=_values(down),spikes=_values(spike>0))
    _require(all(s == (u and r and not d) for s,u,r,d in zip(
        row["spikes"],row["supra"],row["refr_open"],row["down"],strict=True)),
        "Wave69 emitted mask fails native gate reconciliation")
    if scope.cue_plan is not None:
        cue=row.get("cue")
        _require(cue is not None and cid not in scope.cue_pending,"Wave74 missing threshold receipt")
        n=len(row["spikes"])
        _require(len(cue["stock_theta"])==len(cue["delta_mv"])==n,"Wave74 threshold vector mismatch")
        crossings=[v>t and v<=stock for v,t,stock in zip(row["v_s"],row["theta"],cue["stock_theta"],strict=True)]
        cue["local_supra_cross_up"]=sum(crossings)
        cue["local_spikes_gained"]=sum(c and s for c,s in zip(crossings,row["spikes"],strict=True))
    scope.rows.append(row)
    del scope.pending[cid]


def associate_threshold(trace, rows, columns):
    """Only unambiguous actual selected-prefix physical frames may be aligned."""
    rows_by = {}
    frequency=Counter()
    for r in rows:
        rows_by.setdefault((r["tick"],r["column_id"]),[]).append(r)
    tracked=set(columns)
    keys=[]
    for r in trace:
        keys.append({(f["tick_id"],cid) for f in r["physical"].get("frames") or []
                     for cid in f["active_zones"] if cid in tracked})
        frequency.update(keys[-1])
    counts=Counter(observed=len(rows),expected=sum(len(k) for k in keys))
    used=set()
    positions=[]
    for r, k in zip(trace,keys,strict=True):
        matched=[]
        for i in sorted(k):
            found=rows_by.get(i,[])
            if len(found)==1 and frequency[i]==1:
                matched.append(found[0]);used.add(i);counts["matched"]+=1
            elif found:
                counts["ambiguous"]+=1
            else:
                counts["missing"]+=1
        positions.append({"position":r["position"],"prefix":r["prefix"],"rows":matched})
    counts["unassigned"]=len(rows)-sum(len(rows_by[i]) for i in used)
    cue=[r["cue"] for r in rows if "cue" in r]
    origin=[r["origin"] for r in cue if "origin" in r]
    origin_totals={}
    if origin:
        origin_totals={"origin_rows":len(origin),
            "origin_retained_contacts":sum(r["retained_contacts"] for r in origin),
            "origin_reversed_contacts":sum(r["reversed_contacts"] for r in origin),
            "origin_unrecognized_contacts":sum(r["unrecognized_contacts"] for r in origin),
            "origin_positive_term_l1":sum(r["origin_positive_term_l1"] for r in origin),
            "origin_positive_samples":sum(t>0 for r in origin for t in r["top"]),
            "origin_winner_samples":sum(c>0 for r in origin for c in r["confidence"]),
            "origin_tie_samples":sum(t>0 and c==0 for r in origin for t,c in zip(r["top"],r["confidence"],strict=True))}
    return {"counts":dict(counts),"positions":positions,
            **({"cue_dose":{"rows":len(cue),**origin_totals,**{f:sum(r[f] for r in cue)
                    for f in ("open_contact_samples","positive_contact_term_l1","nominal_local_l1_mv",
                              "requested_l1_mv","actual_l1_mv","modulated_cells","local_supra_cross_up",
                              "local_spikes_gained")}}} if cue else {}),
            "all_execution_dose":{"rows":len(rows),"added_l1":sum(r["added_l1"] for r in rows),
                "stock_l1":sum(r["stock_l1"] for r in rows),"gain_cells":sum(r["gain_cells"] for r in rows)}}


BOUNDARIES=("stock_direct","applied_direct","basal","v_d","v_a","v_s","theta","margin_mv",
            "supra","refr_open","down","spikes")


def _prefix_index(positions):
    r={}
    for p in positions:
        k=(p["position"],tuple(p["prefix"]))
        _require(k not in r,"Wave69 ambiguous selected prefix")
        r[k]=p["rows"]
    return r


def compare_threshold(a,b):
    """Actual cell-level survival across same frame/zone/prefix. No imputed rows."""
    _require(set(a)==set(b),"Wave69 unmatched panel")
    totals=Counter();cases={}
    for key in a:
        x,y=a[key],b[key]
        _require(x["split"]==y["split"] and x["expected_ids"]==y["expected_ids"],"Wave69 changed panel")
        i,j=_prefix_index(x["wave69_threshold"]["positions"]),_prefix_index(y["wave69_threshold"]["positions"])
        count=Counter(common_prefixes=len(set(i)&set(j)),a_only_prefixes=len(set(i)-set(j)),b_only_prefixes=len(set(j)-set(i)))
        rows=[]
        for k in sorted(set(i)&set(j)):
            def index(v):
                out={(r["tick"],r["column_id"]):r for r in v}
                _require(len(out)==len(v),"Wave69 duplicate frame")
                return out
            p,q=index(i[k]),index(j[k])
            count["a_only_rows"]+=len(set(p)-set(q)); count["b_only_rows"]+=len(set(q)-set(p))
            for loc in sorted(set(p)&set(q)):
                u,v=p[loc],q[loc]
                _require(u["shape"]==v["shape"],"Wave69 unmatched cell geometry")
                n=len(u["spikes"])
                count["matched_rows"]+=1;count["matched_cells"]+=n
                changed={}
                for f in BOUNDARIES:
                    _require(len(u[f])==len(v[f])==n,"Wave69 unmatched cell vector")
                    diff=sum(c!=d for c,d in zip(u[f],v[f],strict=True))
                    changed[f]=diff
                    count[f+"_changed_cells"]+=diff
                    count[f+"_changed_rows"]+=diff>0
                count["direct_changed_no_soma_cells"]+=sum(c!=d and e==f for c,d,e,f in zip(u["applied_direct"],v["applied_direct"],u["v_s"],v["v_s"],strict=True))
                count["margin_changed_no_supra_cells"]+=sum(c!=d and e==f for c,d,e,f in zip(u["margin_mv"],v["margin_mv"],u["supra"],v["supra"],strict=True))
                count["supra_cross_up"]+=sum(not c and d for c,d in zip(u["supra"],v["supra"],strict=True))
                count["supra_cross_down"]+=sum(c and not d for c,d in zip(u["supra"],v["supra"],strict=True))
                count["spike_gained"]+=sum(not c and d for c,d in zip(u["spikes"],v["spikes"],strict=True))
                count["spike_lost"]+=sum(c and not d for c,d in zip(u["spikes"],v["spikes"],strict=True))
                rows.append({"position":k[0],"prefix":list(k[1]),"tick":loc[0],"column_id":loc[1],
                    "changed_cells":changed,"margin_delta_l1_mv":sum(abs(c-d) for c,d in zip(u["margin_mv"],v["margin_mv"],strict=True)),
                    "a_added_l1":u["added_l1"],"b_added_l1":v["added_l1"]})
        totals.update(count)
        cases[key]={"counts":dict(count),"rows":rows}
    return {"counts":dict(totals),"cases":cases}
