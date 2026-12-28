"""Actual physiological NREM SWR bridge, declared Phase XXI synthetic trajectories.

Matched initial physiology challenge, not spontaneous sleep evidence. All
observations are from real Life ticks; no direct cloned hippocampal sleep here.
"""
from __future__ import annotations
import argparse, copy, json
from contextlib import nullcontext
from pathlib import Path
from collections import Counter
import torch

from tools.probes.cam_native_phase21 import SPECS, MODULES, MODE, _build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism_core import ZiwagoOrganism
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_physical_swr import physical_swr_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.memory.hippocampus import _episode_chronology, _chronology_key, _chronology_conflicts, _provenance_adjacent

ARMS = ("unconditioned", "unconditioned_scoped", "legacy", "native", "chronological", "utility")
TICKS = 64


def edges(h):
    rec = [_episode_chronology(x) for x in h.episodes]
    counts = Counter(_chronology_key(x) for x in rec if x)
    conflicts = _chronology_conflicts(rec)
    return rec, counts, conflicts, [(i,j) for i in range(len(rec)) for j in range(len(rec))
             if _provenance_adjacent(rec[i],rec[j],1,counts,conflicts)]


def score(h, pairs):
    rows = []
    for i,j in pairs:
        x = h.episodes[i][2].mean(0)
        y = h.episodes[j][2].mean(0) > 0
        pred = h.ca3_predict_next(x) > 0
        tp = int((pred & y).sum())
        rows.append(dict(edge=[i,j],f1=2*tp/max(1,int(pred.sum()+y.sum())),
                         bit_correct=int((pred==y).sum()), exact=bool(torch.equal(pred,y))))
    return rows


def run(seed):
    c,*_ = _build_forks(seed)
    w = ZiwagoOrganism.__new__(ZiwagoOrganism)
    w.core_organism = c
    w.evaluation_depth = 0
    c.external_sleep_phase_fn = w._on_sleep_phase
    pairs = [TokenizedDialogPair("cam_xxii_explicit_synthetic_presentation",c.encode_text(q),c.encode_text(a),2.5,split="train") for q,a in SPECS]
    declarations = tuple((f"presentation-{i%2}",i//2) for i in range(len(pairs)))
    source = runtime_source_sha256()
    origin = c.export_runtime_state()
    sha = data_sha256(origin)
    manifest = training_manifest(pairs,MODULES,1,MODE)

    def restore(snapshot, digest):
        c.load_runtime_state(snapshot,remove_missing_attributes=True)
        if _identity(c)!=digest or c.external_sleep_phase_fn!=w._on_sleep_phase:
            raise RuntimeError("Exact physical owner restore failed")

    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True), episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chronology:
            trained = c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        trained_state = c.export_runtime_state()
        trained_sha = data_sha256(trained_state)
        h = c.life.hippo.episodic
        rec, counts, conflicts, proved = edges(h)
        if len(proved)!=6 or len(chronology)!=8:
            raise RuntimeError("Expected complete actual Phase XXI training trajectories")
        results = {}
        for arm in ARMS:
            restore(trained_state,trained_sha)
            h = c.life.hippo.episodic
            ch = c.chemistry
            if not arm.startswith("unconditioned"):
                # Explicit identical challenge across arms; native gate closed
                # at request and opens only through actual chemistry advance.
                ch.zone_ado.fill_(.7)
                ch.s.ach = .41
                ch.process_s = .6
                ch.s.ado = .6
            before = dict(tick=int(ch.tick), cortex_tick=int(c.moe_cortex.global_clock_tick),
                          time_ms=float(ch.time_ms), ado=float(ch.zone_ado.mean()), ach=float(ch.s.ach),
                          atp=ch.zone_atp.tolist(), process_s=float(ch.process_s))
            owner_sha = _identity(c)
            bank_sha = data_sha256(h.episodes)
            seq = h.w_ca3_seq.clone()
            ap = c.dendritic_plateau_readout.w_swr_dend_out.clone()
            pre = score(h,proved)
            trial = (nullcontext([]) if arm in ("unconditioned","legacy") else
                    physical_swr_trial(w,mode="chronological" if arm=="unconditioned_scoped" else arm,anchor_sha256=owner_sha,source_sha256=source,disposable=True))
            with trial as rows:
                report = copy.deepcopy(w.sleep_cycle(max_ticks=TICKS))
            after = dict(tick=int(ch.tick),cortex_tick=int(c.moe_cortex.global_clock_tick),
                         time_ms=float(ch.time_ms),ado=float(ch.zone_ado.mean()),ach=float(ch.s.ach),
                         atp=ch.zone_atp.tolist(),process_s=float(ch.process_s))
            if after["tick"]-before["tick"]!=TICKS or after["cortex_tick"]-before["cortex_tick"]!=TICKS or report["phase"]!="nrem":
                raise RuntimeError("Physical NREM tick accounting mismatch")
            if data_sha256(h.episodes)!=bank_sha or report["hippocampus_swr_gate"]["nrem_ticks"]!=TICKS:
                raise RuntimeError("Native bank or NREM clock mismatch")
            swr = report.get("hippocampus_sleep",{})
            ids = swr.get("replayed",[])
            sign = -1 if swr.get("replay_direction")=="reverse" else 1
            accepted = []
            ref = seq.clone()
            for a,b in zip(ids,ids[1:]):
                earlier,later = (a,b) if sign==1 else (b,a)
                valid = _provenance_adjacent(rec[a],rec[b],sign,counts,conflicts)
                if valid: accepted.append([earlier,later])
                if arm in ("legacy","unconditioned") or valid:
                    x = h.episodes[earlier][2].mean(0)
                    y = h.episodes[later][2].mean(0)
                    dw = torch.outer(y,x)/max(1.,float(y.sum()))
                    dw.fill_diagonal_(0.)
                    ref = (ref+.03*dw).clamp(-1.,1.)
            exact = torch.equal(ref,h.w_ca3_seq)
            if not exact:
                raise RuntimeError("Actual sequence delta differs from observed native replay writes")
            if arm in ("native","chronological","utility") and (len(rows)!=1 or rows[0]["transition_report"]["accepted"]!=len(accepted)):
                raise RuntimeError("Physical scope/transition ledger mismatch")
            if not arm.startswith("unconditioned") and (not swr.get("swr_gate_open") or report["hippocampus_swr_gate"]["swr_attempt_sample_source"]!="physical_tick"):
                raise RuntimeError("Conditioned challenge failed real native gate")
            if arm=="unconditioned_scoped" and (rows or ids or not torch.equal(seq,h.w_ca3_seq) or not torch.equal(ap,c.dendritic_plateau_readout.w_swr_dend_out)):
                raise RuntimeError("Closed native physiological gate was bypassed")
            results[arm] = dict(before=before,after=after,anchor_sha256=owner_sha,bank_sha256=bank_sha,report=report,scope=rows,
                                proved_edges=accepted,sequence_exact=exact,
                                sequence_delta_norm=float((h.w_ca3_seq-seq).norm()),
                                apical_delta_norm=float((c.dendritic_plateau_readout.w_swr_dend_out-ap).norm()),
                                before_prediction=pre,after_prediction=score(h,proved))
        if len({results[a]["anchor_sha256"] for a in ("legacy","native","chronological","utility")})!=1 or results["unconditioned"]["anchor_sha256"]!=results["unconditioned_scoped"]["anchor_sha256"]:
            raise RuntimeError("Matched physical anchors differ")
        return dict(seed=seed,source_sha256=source,training_manifest=manifest,training_ticks=results["native"]["before"]["tick"],
                    training_updates=trained["spiking_token_updates"],chronology=chronology,
                    residents=rec,proved=proved,arms=results,G3_tested=False,release_permitted=False)
    finally:
        restore(origin,sha)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[17,31,53])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unused output, bounded unique seeds")
    rows=[]
    for seed in a.seeds:
        r=run(seed);rows.append(r)
        print(seed,[(k,len(v["report"].get("hippocampus_sleep",{}).get("replayed",[])),len(v["proved_edges"]),
                    v["apical_delta_norm"],v["report"]["hippocampus_swr_gate"]["swr_attempted"]) for k,v in r["arms"].items()],flush=True)
    with a.out.open("x") as f:json.dump(dict(status="PHYSICAL_NREM_SWR_CHALLENGE_NOT_ACCEPTED",fixtures=rows,
        G3_tested=False,release_permitted=False),f,indent=2,allow_nan=False)
if __name__=="__main__":main()
