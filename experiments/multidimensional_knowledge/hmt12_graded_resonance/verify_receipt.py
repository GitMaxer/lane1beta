"""Offline HMT12 receipt integrity and phase/route diagnostics (no torch).

Reconstruct original dataclasses, exact dtype-tagged physical hashes, cue
schedules and stored diagnostics from downloaded raw JSON. This does not
rerun Flat or recreate the receiver projection, validate the original HMT2
transition from weights, or establish receipt authenticity by itself.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from ziwago.core import event_conditioned_graded_resonance as g
r,h,t,d=g.r,g.h,g.t,g.d


def plane(raw):
    if raw is None:return None
    q=dict(raw);v=q.pop("action");pts=q.pop("points")
    if v is not None:
        v=dict(v);v["harmonic_delta"]=h._array(v["harmonic_delta"],(2,));v["native_delta"]=h._array(v["native_delta"],(h.DIM,));v=h.PlaneAction(**v)
    q["action"]=v;q["points"]=tuple(d.Point(p["fraction"],p["status"],None if p["errors"] is None else tuple(p["errors"])) for p in pts)
    for k in ("address","stock","levels"):q[k]=tuple(q[k])
    return d.Plane(**q)


def plan(raw):
    p=dict(raw);v=dict(p.pop("precision"));v["base_policy"]=t.ThresholdPolicy(**v["base_policy"]);v["policy"]=d.Policy(**v["policy"])
    v["planes"]=tuple(plane(w) for w in v["planes"]);v["selected"]=plane(v["selected"])
    p["precision"]=d.Plan(**v);p["plane"]=plane(p["plane"]);p["policy"]=g.Policy(**p["policy"])
    p["lock"]=None if p["lock"] is None else g.Lock(**p["lock"])
    return g.Plan(**p)


def physical(raw):
    tel=raw["telemetry"];c=dict(tel["chemistry"]);c["zone_state"]=np.array(c["zone_state"],dtype=c["zone_dtype"])
    c=r.ChemicalFrame(**c);comparators=tuple(r.Comparator(**v) for v in tel["comparators"])
    telem=r.TickEvidence(tel["frame_sha"],c,comparators);types=tuple(raw["dtypes"])
    return g.PhysicalTick(telem,*(np.array(raw[k],dtype=dt) for k,dt in zip(("spikes","weights","router"),types)),types)


def pulse(raw):
    a=dict(raw["arm"]);a["frames"]=tuple(h.EventFrame(**f) for f in a["frames"])
    return g.PulseArm(h.Arm(**a),raw["sent"],tuple(physical(v) for v in raw["physical"]))


def observation(raw):
    return g.Observation(raw["plan_sha"],raw["origin"],tuple(g.Phase(tuple(v["pulses"]),tuple(
        g.Level(l["fraction"],tuple(pulse(w) for w in l["arms"])) for l in v["levels"])) for v in raw["phases"]))


def route_diagnostic(level,zone):
    # With unchanged raw spikes and source, unsaturated zone-delivered cells
    # can be checked for compatibility with the actual change in router gain.
    # Other physical factors (ATP/Ado, NE/DA, release etc.) co-vary; this is
    # explicitly NOT a mediation or proof of the route-only mechanism.
    b,_,p,m=level.arms;rows=[]
    for i,(bf,pf,mf) in enumerate(zip(b.arm.frames,p.arm.frames,m.arm.frames)):
        bs,ps,ms=(w.physical[i].spikes for w in (b,p,m))
        if not (np.array_equal(bs,ps) and np.array_equal(bs,ms)
               and np.array_equal(bf.final_source,pf.final_source) and np.array_equal(bf.final_source,mf.final_source)):
            continue
        mask=(bf.final_source==zone)&(bf.activity>h.EPS)&(bf.activity<2)&(pf.activity<2)&(mf.activity<2)
        weights=[float(w.physical[i].weights[zone]) for w in (b,p,m)]
        if not np.any(mask) or weights[0]<=h.EPS:continue
        response=(pf.activity[mask]-mf.activity[mask])/(2*bf.activity[mask]);routing=(weights[1]-weights[2])/(2*weights[0])
        norm=float(np.linalg.norm(response));res=float(np.linalg.norm(response-routing))
        rows.append(dict(relative_tick=i+1,cells=int(mask.sum()),route_relative_odd=routing,
            mesh_relative_odd_mean=float(response.mean()),relative_residual_to_gate=None if norm<=h.EPS else res/norm,
            relative_mesh_l2=norm,raw_spikes_exact=True))
    return rows


def inspect_record(row,target,origin="native"):
    if not __debug__: raise RuntimeError("receipt verification requires Python assertions enabled")
    p=plan(row["plan"]);obs=observation(row["observation"]);ev=row["evaluation"];b=row["boundary"]
    assert p.identity==obs.plan_sha and obs.origin==origin and ev["target"]==target and p.status=="ready"
    assert tuple(q.pulses for q in obs.phases)==g.PULSES and p.work_ticks==g.WORK
    assert p.integrated_norm<=p.policy.max_integrated_relative_norm
    cue=np.array(b["initial"]["cue"],dtype=np.float64);action=p.plane.action;th=p.threshold
    anchor=b["anchor"];tick=b["post"]["tick"]
    common=None;starts=set();max_dose=0.;max_precision=0.;count=0
    for phase in obs.phases:
        assert tuple(q.fraction for q in phase.levels)==p.plane.levels
        for l in phase.levels:
            assert len(l.arms)==4 and l.arms[0].identity==l.arms[1].identity
            common=l.arms[0] if common is None else common
            assert l.arms[0].identity==common.identity
            delta=l.fraction*action.native_delta;tol=max(h.EPS,1e-4*float(np.linalg.norm(delta)))
            for w,sign in zip(l.arms,(0,0,1,-1)):
                a=w.arm;starts.add(a.start_sha)
                assert np.array_equal(a.cue,cue) and a.vocabulary==tuple(b["vocabulary"]) and a.restored_sha==anchor
                assert tuple(f.tick for f in a.frames)==tuple(range(tick+1,tick+g.HORIZON+1)) and len(w.physical)==g.HORIZON
                dose=0.
                for i,(sent,raw,f) in enumerate(zip(w.sent,w.physical,a.frames),1):
                    raw.validate(f);count+=1
                    if sign and i in phase.pulses:
                        eps=float(np.linalg.norm(sent-cue-sign*delta))/tol;assert eps<=1 and np.any(sent!=cue)
                        max_precision=max(max_precision,eps);assert np.array_equal(sent,w.sent[phase.pulses[0]-1])
                    else:assert np.array_equal(sent,cue)
                    dose+=float(np.linalg.norm(sent-cue)/np.linalg.norm(cue))
                    if i<phase.pulses[0]:assert f.identity==common.arm.frames[i-1].identity and raw.identity==common.physical[i-1].identity
                assert dose<=p.policy.max_integrated_relative_norm;max_dose=max(max_dose,dose)
    assert len(starts)==1 and count==g.WORK
    results=[];vectors=[]
    for i,(early,aligned) in enumerate(zip(*(phase.levels for phase in obs.phases))):
        for x,y in zip(early.arms,aligned.arms):assert np.array_equal(x.sent[np.array(g.PULSES[0])-1],y.sent[np.array(g.PULSES[1])-1])
        ea,_=g._measure(early,g.PULSES[0],action.zone,th);aa,local=g._measure(aligned,g.PULSES[1],action.zone,th);vectors.append(local)
        er=g._readout(early,target,th);ar=g._readout(aligned,target,th);stored=ev["contrasts"][i]
        for key,v in (("early",ea),("aligned",aa),("early_readout",er),("aligned_readout",ar)):assert stored[key]==t._json_data(v),(key,stored[key],t._json_data(v))
        assert stored["fraction"]==early.fraction
        ratio=aa.local_per_dose/ea.local_per_dose if ea.local_per_dose>h.EPS else None
        gain=ar.odd-er.odd
        assert stored["local_phase_ratio"]==ratio and stored["phase_odd_gain"]==gain
        # Reconstruct the recorded verdict from the raw metric fields, not just
        # verify a checksum of the original report.
        status=("event_topology_changed" if not ea.topology_exact or not aa.topology_exact else
            "pulse_chemistry_refused" if not ea.chemistry_ok or not aa.chemistry_ok else
            "phase_prediction_miss" if ea.pulse_event_ticks or aa.pulse_event_ticks!=g.PULSES[1] else
            aa.status if aa.status!="graded_local_response" else
            "no_amplitude_phase_advantage" if aa.local_per_dose<g.MIN_PHASE_RATIO*ea.local_per_dose else
            ar.status if ar.status!="qualified_readout" else
            "no_readout_phase_advantage" if gain<th.min_gain else "phase_graded_credit")
        assert status==stored["status"]
        results.append(dict(contrast=stored,early_route=route_diagnostic(early,action.zone),aligned_route=route_diagnostic(aligned,action.zone)))
    coherence=[];contrasts=ev["contrasts"]
    for i,(x,y) in enumerate(zip(vectors,vectors[1:])):
        nx,ny=float(np.linalg.norm(x)),float(np.linalg.norm(y));cos=nr=None
        if x.shape==y.shape and x.size and min(nx,ny)>h.EPS:
            cos=float(np.clip(np.dot(x,y)/(nx*ny),-1,1))
            sx,sy=(contrasts[k]["aligned"]["local_per_dose"] for k in (i,i+1))
            nr=max(sx/sy,sy/sx) if min(sx,sy)>h.EPS else None
        coherence.append([cos,nr])
    assert coherence==ev["coherence"]
    low=contrasts[0];pair=coherence[-1]
    admissible=(low["status"] in ("phase_graded_credit","local_amplitude_below_floor", "insufficient_directional_gain",
        "no_readout_phase_advantage","no_amplitude_phase_advantage") and low["aligned_readout"]["gain"]>=-th.protected_slack
        and low["aligned_readout"]["odd"]>=-th.protected_slack)
    status=("phase_graded_hypothesis" if all(v["status"]=="phase_graded_credit" for v in contrasts[-2:])
        and admissible and pair[0] is not None and pair[0]>=th.direction_cos and pair[1] is not None and pair[1]<=th.norm_ratio
        else "no_qualified_graded_hypothesis")
    assert ev["status"]==status
    sha=h._digest(p.identity,obs.origin,target,[[[w.identity for w in l.arms] for l in phase.levels] for phase in obs.phases],ev["contrasts"],ev["coherence"],ev["status"])
    assert sha==ev["evidence_sha"]
    return dict(boundary_tick=tick,form=[b["previous"]["token"],b["initial"]["token"]],plane=list(p.plane.address),
        zone=action.zone,locked=p.lock is not None,max_actual_integrated_norm=max_dose,max_fp32_residual_to_tolerance=max_precision,
        verified_frames=count,evidence_sha=sha,evaluation=ev["status"],levels=results)


def verify(payload):
    """Verify the complete registered HMT12 campaign, not an arbitrary subset."""
    if not __debug__: raise RuntimeError("receipt verification requires Python assertions enabled")
    assert payload["origin"]=="native" and payload["horizon"]==g.HORIZON and payload["pulse_schedules"]==t._json_data(g.PULSES)
    assert payload["target"]==7
    full=payload["full_excludes_first_three_hmt11_ready_boundaries"]
    assert type(full) is bool
    rotations=(3,97) if full else (3,)
    forms=[(i%8,(i*3+1+i//8)%8) for i in range(24 if full else 3)]
    groups=payload["raw_records"]; campaigns=payload["campaigns"]
    assert tuple(gp["rotation"] for gp in groups)==rotations
    assert tuple(c["rotation"] for c in campaigns)==rotations
    out=[]
    for group,campaign in zip(groups,campaigns,strict=True):
        assert len(group["records"])==len(campaign["attempts"])==len(forms)
        rows=[]
        for raw,summary,form in zip(group["records"],campaign["attempts"],forms,strict=True):
            b=raw["boundary"]
            assert b["post"]["tick"]==summary["tick"]
            assert tuple(summary["form"])==form==(b["previous"]["token"],b["initial"]["token"])
            if raw["observation"] is None:
                assert summary["work_ticks"]==0 and raw["evaluation"] is None and summary["status"]!="observed"
                continue
            assert summary["status"]=="observed" and raw["evaluation"] is not None
            v=inspect_record(raw,payload["target"])
            assert summary["evaluation"]==v["evaluation"] and summary["work_ticks"]==v["verified_frames"]==g.WORK
            assert summary["address"]==v["plane"] and summary["locked"]==v["locked"]
            rows.append(v)
        assert len(rows)==campaign["observed"] and sum(v["verified_frames"] for v in rows)==campaign["probe_ticks"]
        out.append(dict(rotation=group["rotation"],raw_verified=rows,summary=campaign))
    count=sum(v["verified_frames"] for c in out for v in c["raw_verified"])
    boundaries=sum(len(c["raw_verified"]) for c in out)
    assert count==sum(c["probe_ticks"] for c in campaigns) and boundaries==sum(c["observed"] for c in campaigns)
    return dict(origin="native",target=payload["target"],campaigns=out,verified_frames=count,verified_boundaries=boundaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("receipt",type=Path);args=parser.parse_args();raw=args.receipt.read_bytes()
    v=verify(json.loads(raw));v["raw_json_sha256"]=hashlib.sha256(raw).hexdigest()
    print(json.dumps(v,indent=2,sort_keys=True,allow_nan=False))
