"""Reproducible, bounded paired HMT13 campaign; actual owner only for --native."""
from __future__ import annotations
from collections import Counter
import argparse
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import core as c
g,h,t,a,s=c.g,c.h,c.t,c.a,c.s


def synthetic_campaign():
    from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.test_adaptive import synthetic
    rows=[]
    for seed in range(42,50):
        for kind in ("positive","single","silent","chemistry","phase_null","logit_only","spike_switch",
                     "nonlocal","recurrent","small_score","reverse","metabolic"):
            z,bank,b,p,o=synthetic(kind,seed=seed);e=c.assess(z.r,bank,b,p,o,target=10)
            rows.append(dict(seed=seed,kind=kind,status=e.status,work=o.physical_ticks,
                levels=[x.status for x in e.contrasts],evidence_sha=e.evidence_sha))
    return dict(origin="synthetic",rows=rows,counts=dict(Counter(r["status"] for r in rows)),
                qualified_skills=0,production_enabled=False)


def _row(obs,ev):
    return dict(schedule=t._json_data(obs.schedule),status=ev.status,work_ticks=obs.physical_ticks,
        integrity=t._json_data(ev.integrity),contrasts=t._json_data(ev.contrasts),coherence=t._json_data(ev.coherence),
        observation_sha=obs.identity,evidence_sha=ev.evidence_sha)


def native_campaign(*,full=False,raw=False):
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.organism import harmonic_native_probe as n
    from ziwago.organism import harmonic_skill_probe as skill
    from ziwago.organism import harmonic_graded_probe as graded
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import native
    torch.set_num_threads(1);groups=[];raw_groups=[];target=7;parity=None
    historical_forms={(1,4),(4,5),(7,6),(2,0),(5,1),(3,4)}
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"vocab.json").write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (root/"merges.txt").write_text("#version: 0.2\n")
        for rotation in ((3,97,17) if full else (3,)):
            torch.manual_seed(19);owner=tiny_core()
            owner.vsa_encoder=CompositionalVSABPEEncoder(str(root/"vocab.json"),str(root/"merges.txt"),n_base=9)
            owner._vec64_cache={};owner.spiking_language_loop.ensure_tokens(list(range(9)))
            owner.eos_token_id=8;owner.life.cfg.ticks_per_token=1
            receiver=n.capture_receiver(owner,a.HarmonicGeometry.fixed(),owner_id=f"small-flat-role-{rotation}",module_to_zone=(0,1)*4)
            table=owner.vsa_encoder.compile_harmonic_microzones(list(range(8)))
            def pair(label,bins):
                return a.h.PairBatch(tuple(f"{label}-{i}" for i in range(len(bins))),bins,
                    a.h.shift_bins(bins,np.full(8,rotation)),np.ones(bins.shape[:2],bool))
            law=a.qualify_role_transport(a.RolePairEvidence(receiver.owner,(0,)*4,pair("fit",table.bins[:4])),
                                        a.RolePairEvidence(receiver.owner,(0,)*4,pair("held",table.bins[4:])))
            def ch():return a.capture_native_chemistry(owner.chemistry,receiver.zones,owner_id=receiver.owner)
            start=ch().tick;state=a.initial_resonance(receiver.geometry,ch());bank=s.initial_bank(receiver,tick=start)
            modules=tuple(range(h.M));rows=[];raw_rows=[];ready=launched=0;lock=None;lock_tick=None
            def advance(source,initial):
                nonlocal state
                pre=ch();cue=owner.vsa_encoder.project_token_to_cortex(source).float()
                out=owner.life.present(owner,cue,plastic_override=False,hippocampal_learning_override=False,
                    dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
                b=skill.capture_boundary(owner,receiver,state,pre,out.zone_event_frames[-1],source,initial,law,modules,disposable=True)
                state,_=s.boundary_state(receiver,b)
                return b
            for i in range(8):advance(i%8,(i+1)%8)
            forms=[(i%8,(i*(5 if rotation==17 else 3)+(2 if rotation==17 else 1)+i//8)%8) for i in range(24 if full else 3)]
            for source,initial in forms:
                b=advance(source,initial);anchor=capture_native_checkpoint(owner)
                plan=g.propose(receiver,bank,b);preflight=plan.status
                if preflight=="ready":ready+=1
                row=dict(tick=b.post.tick,form=[source,initial],preflight=preflight,status=preflight)
                locked=g.propose(receiver,bank,b,lock=lock) if lock is not None else None
                if locked is not None:row["locked_preflight"]="overlapping_clock" if b.post.tick<=lock_tick+g.HORIZON else locked.status
                if preflight=="ready" or row.get("locked_preflight")=="ready":
                    if full and rotation!=17 and ready<=3 and lock is None:row["status"]="excluded_hmt11_source"
                    elif rotation==17 and (source,initial) in historical_forms:row["status"]="excluded_hmt12_form"
                    elif launched>=(2 if rotation==17 else 3 if full else 1):row["status"]="predeclared_campaign_budget"
                    else:
                        if lock is None:lock=g.Lock(plan.plane.address,plan.plane.levels);lock_tick=b.post.tick
                        elif row.get("locked_preflight")=="ready":plan=locked
                        launched+=1;res={}
                        for mode in ("fixed","adaptive"):
                            status,actual,obs=native.collect(owner,receiver,bank,b,disposable=True,mode=mode,lock=plan.lock)
                            if actual.identity!=plan.identity or anchor!=capture_native_checkpoint(owner):raise RuntimeError("paired exact source/rollback mismatch")
                            if obs is None:
                                row[mode]=dict(status=status,work_ticks=0)
                                continue
                            ev=c.assess(receiver,bank,b,plan,obs,target=target)
                            res[mode]=(obs,ev);row[mode]=_row(obs,ev)
                        row["status"]="paired" if len(res)==2 else "incomplete_pair"
                        row["address"]=list(plan.plane.address);row["locked"]=plan.lock is not None
                        if len(res)==2:
                            f=res["fixed"][0];ad=res["adaptive"][0]
                            if f.baseline.identity!=ad.baseline.identity or f.sham.identity!=ad.sham.identity:
                                raise RuntimeError("same-anchor paired controls diverged")
                            if parity is None:
                                status,p12,old=graded.collect(owner,receiver,bank,b,disposable=True,lock=plan.lock)
                                if status!="observed" or p12.identity!=plan.identity:raise RuntimeError("legacy comparison incomplete")
                                new=c.as_hmt12(f)
                                old_e=g.assess(receiver,bank,b,plan,old,target=target);new_e=g.assess(receiver,bank,b,plan,new,target=target)
                                exact=([[tuple(w.identity for w in l.arms) for l in p.levels] for p in old.phases]
                                       == [[tuple(w.identity for w in l.arms) for l in p.levels] for p in new.phases]
                                       and old_e.evidence_sha==new_e.evidence_sha)
                                if not exact or anchor!=capture_native_checkpoint(owner):raise RuntimeError("shared replay does not exactly reproduce original HMT12")
                                parity=dict(exact=exact,rotation=rotation,tick=b.post.tick,legacy_ticks=p12.work_ticks,
                                    shared_ticks=f.physical_ticks,legacy_sha=old_e.evidence_sha,recomposed_sha=new_e.evidence_sha)
                            if raw:raw_rows.append(dict(boundary=t._json_data(b),plan=t._json_data(plan),
                                fixed=t._json_data(res["fixed"][0]),adaptive=t._json_data(res["adaptive"][0]),
                                fixed_evaluation=t._json_data(res["fixed"][1]),adaptive_evaluation=t._json_data(res["adaptive"][1])))
                if anchor!=capture_native_checkpoint(owner):raise RuntimeError("source changed")
                rows.append(row)
            groups.append(dict(rotation=rotation,rows=rows,source_ticks=ch().tick-start,ready=ready,launched=launched,
                rollback=True,qualified_skills=len(bank.skills),locked=t._json_data(lock)))
            if raw:raw_groups.append(dict(rotation=rotation,records=raw_rows))
    if parity is None:raise RuntimeError("no actual exact parity comparison")
    out=dict(origin="native",organism="actual tiny CPU Flat 2x32, real VSA projection",weight_seed=19,
        target=target,registered_target="HMT11 h=7",controlled_role_prior=True,production_enabled=False,
        independent_model_generalization=False,legacy_parity=parity,groups=groups)
    for mode in ("fixed","adaptive"):
        rows=[row[mode] for group in groups for row in group["rows"] if mode in row]
        levels=[level for row in rows for level in row.get("contrasts",[])]
        out[mode]=dict(work_ticks=sum(row["work_ticks"] for row in rows),statuses=dict(Counter(row["status"] for row in rows)),
            contrasts=len(levels),phase_matches=sum(not x["early"]["pulse_event_ticks"] and x["aligned"]["pulse_event_ticks"]==row["schedule"]["aligned"]
                for row in rows for x in row.get("contrasts",[])),
            statuses_by_level=dict(Counter(x["status"] for x in levels)),
            grade_local=sum(x["aligned"]["status"]=="graded_local_response" for x in levels),
            grade_total_local=sum(x["aligned_total_local_energy"]>=c.MIN_TOTAL_LOCAL_ENERGY for x in levels),
            factors=dict(Counter(x["aligned_factor"]["status"] for x in levels)),
            max_readout_gain=max((x["aligned_readout"]["gain"] for x in levels),default=None),
            winner_changes=sum(x["aligned"]["winners"][2]!=x["aligned"]["winners"][0] for x in levels))
    if raw:out["raw_groups"]=raw_groups
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--native",action="store_true");args=p.parse_args()
    print(json.dumps(native_campaign(full=True,raw=True) if args.native else synthetic_campaign(),allow_nan=False,separators=(",",":")))
