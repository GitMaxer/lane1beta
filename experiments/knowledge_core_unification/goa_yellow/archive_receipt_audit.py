"""Retrospective audit of two already-published NKB archive artifacts.

This never creates a live Record/StockRoleMatch/CoordinateLease or native
Event. The only raw local window in these pinned artifacts is ordinary NKB1
CB, NOT the acquired RACR RoleWindow. We check the fields actually archived;
missing exact gain, ordered role inventory, current page/source authority and
own local Event counts remain unavailable, not reconstructed.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math

SMOKE = "experiments/knowledge_core_unification/native_knowledge_consolidation/evidence/smoke_ci.json"
SMOKE_SHA = "61fe2a36aace65c3c99030604e622b673abacb1b1d8452f8da3e3b58a245263f"
ROLE_AGG = "experiments/knowledge_core_unification/nkb2_role_resonance/aggregate.json"
ROLE_AGG_SHA = "a1105610cc4fab15b6bb3dc79099d398474a613a3c79c51f6aa086c8ec091de8"


def _int(x):
    if type(x) is not int or x<0:
        raise ValueError("nonnegative archived count/clock required")
    return x


def _num(x):
    if type(x) not in (int,float) or not math.isfinite(x):
        raise ValueError("finite archived numeric field required")
    return float(x)


def _bounded(x):
    x=_num(x)
    if not 0<=x<=1:
        raise ValueError("bounded archived coefficient required")
    return x


def _digest(x):
    if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError("archived SHA-256 field required")
    return x


def _load(root, path, digest):
    raw=(Path(root)/path).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("archive checksum mismatch: "+path)
    return json.loads(raw)


@dataclass(frozen=True, slots=True)
class ArchiveWindowDiagnostic:
    reported_ticks: int
    contiguous_frames: int
    unique_active_deliveries: int
    positive_doses: int
    afferent_changed_positive_rows: int
    reported_page_rows: int
    explicit_source_fallback_rows: int
    distinct_reported_geometry_hashes: int
    dose_upper_checks: int
    dose_at_upper_bound: int
    positive_dose_sum: float
    max_upper_residual: float
    exact_role_schedule_rows: None = None
    exact_dose_rows: None = None
    authenticated_local_event_rows: None = None
    current_authority: bool = False
    execution_permitted: bool = False


def audit_nkb1_window(window, *, max_gain=.1, min_energy=.25,
                      max_ticks=64) -> ArchiveWindowDiagnostic:
    """Ordinary NKB1 CB archive consistency, not live physical qualification.

    `max_gain`/`min_energy` are the pinned smoke.py/default settings, not
    recovered state. Actual bank gain is absent. The upper bound follows
      base_norm * max_gain * min(observed_energy, planned_energy) * lane_weight,
    where lane_weight uses recorded zone/score fields and the documented
    stock CB fallback rule. Equality to that upper bound does not establish
    the missing actual gain or an independent exact dose witness.
    """
    if (type(window) is not dict or window.get("role_addressed") is True or
            type(max_ticks) is not int or not 1<=max_ticks<=1024 or
            not 0<=_num(max_gain)<=.2):
        raise ValueError("ordinary bounded archive window required")
    min_energy=_bounded(min_energy)
    _digest(window["ca3"])
    start,ticks,position=(_int(window[k]) for k in ("start","ticks","position"))
    if not 1<=ticks<=max_ticks or _int(window["operator_calls"])!=3:
        raise ValueError("ordinary CB actual operator/tick schema")
    active=window["active"];weights=window["weights"];energy=window["energy"]
    if (type(active) is not list or type(weights) is not list or type(energy) is not list or
        not active or len(active)!=len(weights) or len(set(active))!=len(active) or
        any(_int(z)>=len(energy) for z in active)):
        raise ValueError("archived active zone/weight schema")
    weights_by={z:_bounded(w) for z,w in zip(active,weights,strict=True)}
    energy=tuple(_bounded(e) for e in energy)
    frames=window["frames"];deliveries=window["deliveries"]
    if (type(frames) is not list or len(frames)!=ticks or type(deliveries) is not list or
            len(deliveries)>ticks*len(active)):
        raise ValueError("archive frame/row count mismatch")
    frame_by={}
    for t,frame in zip(range(start+1,start+ticks+1),frames):
        if type(frame) is not dict or _int(frame["tick"])!=t:
            raise ValueError("noncontiguous archived frame clocks")
        for k in ("spikes","mesh","final_source"):
            _digest(frame[k])
        zones=frame["active"]
        if type(zones) is not list or len(set(zones))!=len(zones) or any(_int(z)>=len(energy) for z in zones):
            raise ValueError("invalid archived frame zones")
        frame_by[t]=set(zones)
    # Recorded resonances contain a page identity and score, but not live
    # page/source version, payload, event authority or stock role inventory.
    resonances={}
    for r in window["resonances"]:
        z=_int(r["zone"]);record=r["record"]
        if (z not in weights_by or type(record) is not str or not record or record=="source" or
            (z,record) in resonances or _bounded(r["weight"])!=weights_by[z]):
            raise ValueError("archived resonance association mismatch")
        score=_num(r["score"])
        if not -1<=score<=1:
            raise ValueError("archived score domain")
        resonances[z,record]=min(1.,weights_by[z]*max(0.,score))
    seen=set();geometries=set();positive=changed=page=fallback=at_upper=0
    doses=[];residuals=[];last=start
    for row in deliveries:
        t,z=_int(row["tick"]),_int(row["zone"])
        if (t<last or (t,z) in seen or t not in frame_by or
                z not in frame_by[t] or z not in weights_by):
            raise ValueError("duplicate/foreign/out-of-order archived delivery")
        last=t;seen.add((t,z))
        kind=row["kind"];tile=_int(row["tile"]);n=_int(row["lane_count"])
        if type(kind) is not str or not kind or kind=="collapsed" or not n or tile>=n:
            raise ValueError("ordinary CB declared separate lane schema")
        geometries.add(_digest(row["geometry"]))
        _digest(row["base"]);_digest(row["afferent"])
        dose,bnorm,e=_num(row["dose"]),_num(row["base_norm"]),_bounded(row["energy"])
        if dose<0 or bnorm<0:
            raise ValueError("negative archived dose/base norm")
        record=row["record"]
        if record=="source":
            fallback+=1;weight=weights_by[z]
        else:
            if (z,record) not in resonances:
                raise ValueError("page row not in recorded resonance association")
            page+=1;weight=resonances[z,record]
        upper=bnorm*max_gain*min(e,energy[z])*weight
        tol=max(1e-12,1e-7*abs(upper))
        if dose>upper+tol:
            raise ValueError("archived dose exceeds documented upper bound")
        if dose>0:
            if row["base"]==row["afferent"] or bnorm<=0 or e<min_energy:
                raise ValueError("positive archived dose lacks changed afferent or metabolic eligibility")
            positive+=1;changed+=1;doses.append(dose)
            residuals.append(abs(upper-dose))
            at_upper+=int(math.isclose(dose,upper,rel_tol=1e-7,abs_tol=1e-12))
        elif row["base"]!=row["afferent"]:
            raise ValueError("zero archived dose changed afferent")
    return ArchiveWindowDiagnostic(ticks,len(frame_by),len(seen),positive,changed,
        page,fallback,len(geometries),len(seen),at_upper,math.fsum(doses),max(residuals,default=0.))


def audit_checkout(root) -> dict:
    smoke=_load(root,SMOKE,SMOKE_SHA)
    if (smoke.get("origin")!="actual_cpu_flat" or smoke.get("shape")!=[2,32] or
        smoke.get("control_exact_parity") is not True or smoke.get("acquisition")!="acquired" or
        _int(smoke["page_count"])!=1 or type(smoke.get("windows")) is not list or
        len(smoke["windows"])!=1):
        raise ValueError("unexpected pinned smoke metadata")
    raw=audit_nkb1_window(smoke["windows"][0])
    role=_load(root,ROLE_AGG,ROLE_AGG_SHA)
    seeds=role["seeds"]
    smoke_ticks=acquired=role_doses=exact=page=fallback=dendritic=paired=dose_matched=0
    arm_summary={}
    for seed in ("28461","28463"):
        r=seeds[seed];s=r["smoke"]
        smoke_ticks+=_int(s["ticks"]);acquired+=_int(s["acquired"])
        for mode in ("role_CB","mixed_role_CB"):
            m=s["modes"][mode]
            role_doses+=_int(m["doses"]);exact+=_int(m["exact_role_doses"])
            page+=_int(m["direct_page_doses"]);fallback+=_int(m["source_fallback_doses"])
            dendritic+=_int(m["dendritic_rows"])
        paired+=_int(s["composition_differential"]["paired"])
        dose_matched+=_int(s["composition_differential"]["dose_matched"])
        for mode,m in r["receiver"]["roles"].items():
            entry=arm_summary.setdefault(mode,{"attempts":0,"complete":0,"decoder_eventful_rows":0})
            entry["attempts"]+=_int(m["attempts"]);entry["complete"]+=_int(m["complete"])
            # This producer counts SLL decoder rows with native_eventful,
            # NOT per-zone authenticated local spike/Mesh Event rows.
            entry["decoder_eventful_rows"]+=_int(m["native_event_rows"])
    return {"scope":"retrospective archive diagnostics only; no new native run or authority",
        "nkb1_raw_smoke":{"path":SMOKE,"sha256":SMOKE_SHA,
          "reported_total_run_ticks":_int(smoke["ticks"]),"reported_training_updates":_int(smoke["native_updates"]),
          "window":asdict(raw),"missing":["acquired_role_window_inventory","actual_bank_gain",
             "current_hkb_fact_source_version_page_event_binding","authenticated_local_event_counts"]},
        "racr_public_aggregate":{"path":ROLE_AGG,"sha256":ROLE_AGG_SHA,
          "historical_smoke_ticks":smoke_ticks,"historical_acquired_pages":acquired,
          "reported_role_doses":role_doses,"reported_exact_role_doses":exact,
          "reported_page_doses":page,"reported_source_fallback_doses":fallback,
          "reported_dendritic_rows":dendritic,"reported_role_mixed_pairs":paired,
          "reported_dose_matched_pairs":dose_matched,"source_only_receiver_arms":arm_summary,
          "raw_role_windows_in_artifact":None,"independent_row_replay_possible":False},
        "new_native_ticks":0,"strict_live_role_audit_exercised":False,
        "current_authority":False,"execution_permitted":False}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    args=p.parse_args();print(json.dumps(audit_checkout(args.root),indent=2,allow_nan=False))
