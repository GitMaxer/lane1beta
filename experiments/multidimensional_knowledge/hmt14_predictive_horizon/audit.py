"""Registered actual CPU campaign, bounded shadows, no target in forecasts."""
from __future__ import annotations
from collections import Counter
import argparse
import json
from pathlib import Path
import tempfile
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import core as c
g,h,t,a,s,m=c.g,c.h,c.t,c.a,c.s,c.m
SEEDS={"fit":(19,23,29),"calibration":(31,37),"held":(41,43)}
OFFSETS={"fit":(1,2,3,4),"calibration":(5,6),"held":(0,7)}
ROTATIONS={19:3,23:97,29:17,31:3,37:97,41:17,43:73}
TARGET=7
SHADOW_BUDGET=2


def native_campaign(*,raw=True):
    import torch
    from ziwago.organism import harmonic_native_probe as n,harmonic_skill_probe as skill
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import native,fixture
    torch.set_num_threads(1);split_examples={};groups=[];raw_records=[];model=cal=None;held=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"vocab.json").write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (root/"merges.txt").write_text("#version: 0.2\n")
        for split,seeds in SEEDS.items():
            samples=[]
            if split=="held":
                model=c.fit(split_examples["fit"]);cal=c.calibrate(model,split_examples["calibration"])
            for seed in seeds:
                rotation=ROTATIONS[seed];owner=fixture.owner(seed,root);weight=fixture.weight_sha(owner)
                receiver=n.capture_receiver(owner,a.HarmonicGeometry.fixed(),owner_id=f"hmt14-owner-{seed}",module_to_zone=(0,1)*4)
                table=owner.vsa_encoder.compile_harmonic_microzones(list(range(8)))
                def pair(label,bins):
                    return a.h.PairBatch(tuple(f"{label}-{i}" for i in range(len(bins))),bins,
                        a.h.shift_bins(bins,np.full(8,rotation)),np.ones(bins.shape[:2],bool))
                law=a.qualify_role_transport(a.RolePairEvidence(receiver.owner,(0,)*4,pair("fit",table.bins[:4])),
                                            a.RolePairEvidence(receiver.owner,(0,)*4,pair("held",table.bins[4:])))
                def ch():return a.capture_native_chemistry(owner.chemistry,receiver.zones,owner_id=receiver.owner)
                start=ch().tick;state=a.initial_resonance(receiver.geometry,ch());bank=s.initial_bank(receiver,tick=start)
                modules=tuple(range(h.M));rows=[];launched=0;probe_ticks=0
                def advance(source,initial):
                    nonlocal state
                    pre=ch();cue=owner.vsa_encoder.project_token_to_cortex(source).float()
                    out=owner.life.present(owner,cue,plastic_override=False,hippocampal_learning_override=False,
                        dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
                    b=skill.capture_boundary(owner,receiver,state,pre,out.zone_event_frames[-1],source,initial,law,modules,disposable=True)
                    state,_=s.boundary_state(receiver,b)
                    return b
                for i in range(8):advance(i,(i+OFFSETS[split][0])%8)
                forms=[(i,(i+offset)%8) for offset in OFFSETS[split] for i in range(8)]
                for source_token,initial in forms:
                    b=advance(source_token,initial);anchor=capture_native_checkpoint(owner)
                    if fixture.weight_sha(owner)!=weight:raise RuntimeError("unintended native weight change")
                    plan,source=native.prepare(owner,receiver,bank,b)
                    row=dict(tick=b.post.tick,form=[source_token,initial],preflight=plan.status,work_ticks=0)
                    if source is not None:
                        if split!="held":
                            example,conn,base=native.baseline(owner,receiver,bank,b,plan,source)
                            obs=integrity=ev=credit=ticket=None;work=c.H
                        else:
                            # Immutable precommit BEFORE any native future tick.
                            ticket=c.forecast(model,cal,source)
                            frozen=ticket.identity
                            run=bool(ticket.calendar.aligned and launched<SHADOW_BUDGET)
                            example,conn,base,obs,integrity,work=native.evaluate(owner,receiver,bank,b,plan,source,
                                model,cal,ticket,execute_signed=run,diagnostic=True)
                            if ticket.identity!=frozen:raise RuntimeError("precommit mutated")
                            launched+=int(run);ev=credit=None
                            if obs is not None:
                                # Targets external to rollout, no update or selection by logits.
                                ev=m._evaluate(plan,obs,TARGET,integrity)
                                credit=c.reserve_credit(obs,ev,plan,source,ticket,target=TARGET)
                            prior,_=c.probabilities(model,source,prior_only=True);prior_cal=c.choose(prior,ticket.threshold)
                            fixed=c.Calendar(g.PULSES[0],g.PULSES[1],0.)
                            actual=m.rendezvous(base,plan.plane.action.zone,plan.threshold)
                            row.update(ticket=t._json_data(ticket),ticket_sha=frozen,matched=c.matched(ticket.calendar,example.labels),
                                prior_calendar=t._json_data(prior_cal),prior_match=c.matched(prior_cal,example.labels),
                                fixed_match=c.matched(fixed,example.labels),oracle_calendar=t._json_data(actual),
                                brier=c.brier(ticket.probabilities,example.labels),prior_brier=c.brier(prior,example.labels),
                                diagnostic_signed=run,credit=t._json_data(credit),evaluation=t._json_data(ev))
                            held.append(row)
                        samples.append(example);probe_ticks+=work
                        row.update(example_sha=example.identity,labels=list(example.labels),work_ticks=work)
                        if raw:raw_records.append(dict(split=split,seed=seed,example=t._json_data(example),boundary=t._json_data(b),
                            plan=t._json_data(plan),connectome=t._json_data(conn),base=t._json_data(base),ticket=t._json_data(ticket),
                            observation=t._json_data(obs),evaluation=t._json_data(ev),credit=t._json_data(credit)))
                    if capture_native_checkpoint(owner)!=anchor or fixture.weight_sha(owner)!=weight:raise RuntimeError("rollback leaked")
                    rows.append(row)
                groups.append(dict(split=split,seed=seed,rotation=rotation,owner=receiver.owner,weight_sha=weight,
                    source_ticks=ch().tick-start,probe_ticks=probe_ticks,rows=rows,rollback=True,qualified_skills=len(bank.skills)))
            split_examples[split]=tuple(samples)
    c._distinct(split_examples["held"]);c._disjoint(split_examples["fit"],split_examples["held"]);c._disjoint(split_examples["calibration"],split_examples["held"])
    if len({g["weight_sha"] for g in groups})!=len(groups):raise RuntimeError("independent owner weight fingerprint collision")
    if not held:raise RuntimeError("no held source evidence")
    issued=[r for r in held if r["ticket"]["calendar"]["aligned"]]
    accepted=[r for r in held if r["ticket"]["admitted"]]
    prior=[r for r in held if r["prior_calendar"]["aligned"]]
    shadow=[r for r in held if r["diagnostic_signed"]]
    credit_counts=Counter(r["credit"]["status"] for r in shadow);hyp_owner={g["owner"] for g in groups if g["split"]=="held" and
        any(r.get("credit") and r["credit"]["status"]=="source_disjoint_hypothesis_only" for r in g["rows"])}
    result=dict(origin="native",scope="actual independent-seed tiny CPU Flat 2x32, shared VSA dictionary, controlled role laws",
        target=TARGET,production_enabled=False,qualified_skills=0,model_sha=model.identity,calibration_sha=cal.identity,
        model_parameters=dict(prior=model.prior.tolist(),scale=model.scale.tolist()),
        calibration=dict(status=cal.status,threshold=cal.threshold,grid=cal.rows),groups=groups,
        split_counts={k:len(v) for k,v in split_examples.items()},owner_fingerprints=len(groups),source_disjoint=True,
        held_metrics=dict(examples=len(held),shadow_issued=len(issued),shadow_matched=sum(r["matched"] for r in issued),
            admitted=len(accepted),admitted_matched=sum(r["matched"] for r in accepted),fixed_matched=sum(r["fixed_match"] for r in held),
            prior_issued=len(prior),prior_matched=sum(r["prior_match"] for r in prior),oracle_ready=sum(r["oracle_calendar"]["status"]=="ready" for r in held),
            mean_brier=float(np.mean([r["brier"] for r in held])),mean_prior_brier=float(np.mean([r["prior_brier"] for r in held])),
            signed=len(shadow),signed_status=dict(credit_counts),physical_evaluations=dict(Counter(r["evaluation"]["status"] for r in shadow)),
            max_readout_gain=max((x["aligned_readout"]["gain"] for r in shadow for x in r["evaluation"]["contrasts"]),default=None),
            max_reserve_loss=max((r["credit"]["max_reserve_loss"] for r in shadow),default=None),
            verified_hypothesis_owners=len(hyp_owner),panel_status="hypotheses_only" if len(hyp_owner)>=2 else "insufficient_source_disjoint_hypotheses"))
    if raw:result["raw_records"]=raw_records
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--native",action="store_true");args=p.parse_args()
    if args.native:out=native_campaign()
    else:
        from experiments.multidimensional_knowledge.hmt14_predictive_horizon.test_contracts import synthetic_campaign
        out=synthetic_campaign()
    print(json.dumps(out,allow_nan=False,separators=(",",":")))
