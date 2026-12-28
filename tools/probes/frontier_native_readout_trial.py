"""Frontier 02.3: detached, actual Flat dendritic last-writer transaction.

This is not a production learning hook. It measures candidate replacement of
the final native EOS writer's two matrices on a disposable, fully stock
post-wave owner; all other stock wave side effects remain live and fixed.
Fixture mode is a small physical seam test, not language acquisition proof.
Full mode uses fresh real GPT-2 BPE/VSA, full ordered Mesh vocabulary and
requires the independent A acquisition gate before any B learning.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from tools.probes.frontier_dynamic_trust_region import (
    Anchor, OldRow, Panel, Policy, Readback, decide,
)
from tools.probes.native_full_vocab_retention import (
    Case, check_vocab, digest, free, observe_windows, rank_metrics,
    verify_window_receipt,
)
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.flat import (
    ExternalEvaluationBackupCache, ZiwagoPureSynapticDialogueOrganismV14 as Flat,
)
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

NAMES = ("w_dend_out", "w_core_dend_out")
ASSET_SHA = {
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}
SEED = 1885
A_WAVES = 3
A_PAIRS = 12
MODULES = ("spiking", "dendritic", "hippocampus")
COORD_TOL = .025
CUE_NORM_TOL = .10
READ_NORM_TOL = .10
MARGIN_TOL = .10


class Abstain(RuntimeError):
    """Expected qualification refusal, not an infrastructure success claim."""


def require(condition, reason):
    if not condition:
        raise Abstain(reason)


def emit(stage, **fields):
    print("FRONTIER023 " + json.dumps({"stage": stage, **fields},
          allow_nan=False, sort_keys=True), flush=True)


@contextmanager
def hook(obj, name, fn):
    had = name in vars(obj)
    old = vars(obj).get(name)
    setattr(obj, name, fn)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


def vec(t):
    return t.detach().cpu().double().clone()


def native_matrix(ro):
    return {name: getattr(ro, name).detach().clone() for name in NAMES}


def same_matrix(ro, expected):
    return all(data_sha256(getattr(ro, k)) == data_sha256(v)
               for k, v in expected.items())


@dataclass
class Block:
    name: str
    indices: torch.Tensor
    base: torch.Tensor
    direction: torch.Tensor
    norm: float


class NativeFootprint:
    """Disjoint normalized directions in the *realized* native write support.

    Target versus other active columns, independently for basal/core. No
    coordinate outside a nonzero stock delta is eligible. All candidates use
    actual float32 realized writes, not just ideal coefficient-space norms.
    """
    def __init__(self, before, after, n_active, target):
        self.before = before
        self.after = after
        self.blocks = []
        require(0 <= target < n_active, "invalid target column")
        for name in NAMES:
            a, b = before[name], after[name]
            require(a.shape == b.shape and a.ndim == 2 and a.shape[1] >= n_active
                    and a.dtype == b.dtype and a.device == b.device
                    and a.is_contiguous() and b.is_contiguous(),
                    "matrix shape/order mismatch")
            require(bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                    "nonfinite native matrices")
            d = b.double() - a.double()
            require(not bool(d[:, n_active:].count_nonzero()), "stock touched padding")
            i = d.flatten().nonzero().flatten()
            for is_target in (True, False):
                ix = i[(i % a.shape[1] == target) == is_target]
                if not ix.numel():
                    continue
                dd = d.flatten()[ix]
                norm = float(dd.norm())
                require(math.isfinite(norm) and norm > 0, "invalid block norm")
                self.blocks.append(Block(name, ix, a.flatten()[ix].clone(),
                                         dd / norm, norm))
        require(1 <= len(self.blocks) <= 4, "no realized eligible stock delta")
        self.proposal = np.asarray([b.norm for b in self.blocks], dtype=np.float64)
        # Stock reconstruction must be bit-exact (including signed zeros).
        reconstructed, _ = self.images(self.proposal)
        require(all(data_sha256(reconstructed[k]) == data_sha256(after[k])
                    for k in NAMES), "stock delta not exactly representable")
        zeros, _ = self.images(np.zeros(len(self.blocks)))
        require(all(data_sha256(zeros[k]) == data_sha256(before[k])
                    for k in NAMES), "zero delta not exactly representable")

    def images(self, coefficients):
        x = np.asarray(coefficients, dtype=np.float64)
        require(x.shape == self.proposal.shape and np.isfinite(x).all(),
                "invalid coefficient vector")
        out = {k: v.clone() for k, v in self.before.items()}
        real_sq = 0.
        for b, c in zip(self.blocks, x):
            v = (b.base.double() + float(c) * b.direction).to(b.base)
            require(bool(torch.isfinite(v).all()), "nonfinite realized write")
            out[b.name].flatten()[b.indices] = v
            real_sq += float((v.double() - b.base.double()).square().sum())
        return out, math.sqrt(real_sq)

    def report(self):
        return {"dimension": len(self.blocks),
                "coordinates": sum(int(b.indices.numel()) for b in self.blocks),
                "blocks": [{"matrix": b.name, "entries": int(b.indices.numel()),
                            "stock_norm": b.norm} for b in self.blocks],
                "stock_norm": float(np.linalg.norm(self.proposal)),
                "stock_reconstruction_exact": True}


def observe_train(core, case: Case, ids):
    """Actual unmodified teacher route; old TRAIN cases only, both roles."""
    require(case.split == "train", "heldout cannot enter admission")
    before = digest(core)
    original = core._language_token_distribution
    score_context = core._language_score_context
    targets = [case.target, core.eos_token_id]
    rows = []

    @wraps(original)
    def distribution(*args, **kw):
        pos = args[2] if len(args) > 2 else kw["pos"]
        prefix = args[1] if len(args) > 1 else kw["prefix"]
        require(pos == len(rows) and pos < 2 and list(prefix) == targets[:pos],
                "teacher identity/prefix mismatch")
        routes = []
        @wraps(score_context)
        def context(*a, **k):
            # Readout and TDR are the first two direct score-context calls
            # from _language_token_components. Episodic call is nested.
            caller = sys._getframe(1).f_code.co_name
            value = score_context(*a, **k)
            if caller == "_language_token_components":
                routes.append((isinstance(a[1], dict), vec(value)))
            return value
        start = int(core.chemistry.tick)
        with hook(core, "_language_score_context", context):
            with observe_windows(core) as windows:
                tokens, logits, out, l5 = original(*args, **kw)
        end = int(core.chemistry.tick)
        frames, physical = verify_window_receipt(core, out, windows, start, end, 0)
        require(tokens == list(ids) and frames and len(routes) >= 2
                and not routes[0][0] and routes[1][0],
                "native readout/TDR route/vocabulary mismatch")
        r, t = routes[0][1], routes[1][1]
        meta = core._last_mesh_context
        tdr = core._last_tdr_report
        require(r.shape == t.shape == (64,) and bool(torch.isfinite(r).all())
                and bool(torch.isfinite(t).all()), "invalid context vectors")
        require(abs(float(r.norm())-meta["readout_norm"]) < 2e-6
                and abs(float(t.norm())-meta["tdr_norm"]) < 2e-6
                and isinstance(tdr, dict) and tdr.get("decoder_whitelist") is False,
                "native context provenance mismatch")
        loop = core.spiking_language_loop
        event = bool(loop.last_spike_nonzero)
        read = vec(loop.decoder_input(loop.last_features))
        require(event and bool(torch.isfinite(read).all()) and float(read.norm()) > 0,
                f"old_{case.key}_role_{pos}_event_unavailable")
        observed = rank_metrics(logits,tokens,targets[pos],eventful=event,eos=core.eos_token_id)
        direct = read.to(loop.w_projector) @ loop.w_projector
        require(torch.allclose(direct, logits, atol=2e-6, rtol=2e-6),
                "native full-vocab Mesh read parity failed")
        rows.append({"position": pos, "role": "STOP" if pos else "CONTINUE",
                     "target": targets[pos], "prefix": list(prefix),
                     "readout": r, "tdr": t, "mesh": read,
                     "margin": observed["margin"], "rank": observed["rank"],
                     "nll": observed["nll"], "eventful": event,
                     "frames": frames,"physical_frames": physical,
                     "tdr_selected": list(tdr.get("selected_tokens", ()))})
        return tokens, logits, out, l5

    with hook(core, "_language_token_distribution", distribution):
        report = core.teacher_forced_likelihood(case.prompt, case.color, use_tdr=True)
    require(report.get("available") is True and len(rows) == 2,
            "incomplete old native roles")
    require(digest(core) == before, "old native teacher rollback mismatch")
    return rows


def public_rows(rows):
    return [{**{k:v for k,v in row.items() if k not in ("readout","tdr","mesh")},
             **{k:{"sha":data_sha256(row[k]),"norm":float(row[k].norm()),
                   "values":row[k].tolist()} for k in ("readout","tdr","mesh")}}
            for row in rows]


def old_panel(case, rows, reference, receipt):
    atoms, tolerances = [], []
    for row, ref in zip(rows, reference):
        require(row["position"] == ref["position"] and row["target"] == ref["target"]
                and row["eventful"], "old receipt identity unavailable")
        key = case.key + "/" + row["role"]
        for name in ("readout", "tdr"):
            atoms.extend(OldRow(f"{key}/{name}/{i}", float(x), True)
                         for i,x in enumerate(row[name]))
            tolerances.extend([COORD_TOL]*64)
            atoms.append(OldRow(f"{key}/{name}/l2_drift",
                                float((row[name]-ref[name]).norm()),True))
            tolerances.append(CUE_NORM_TOL)
        atoms += [OldRow(f"{key}/mesh/l2_drift",float((row["mesh"]-ref["mesh"]).norm()),True),
                  OldRow(f"{key}/full_vocab_margin",float(row["margin"]),True)]
        tolerances += [READ_NORM_TOL,MARGIN_TOL]
    return Panel(tuple(atoms),receipt), tuple(tolerances)


def pair(core, case):
    require(case.split == "train", "training only")
    return TokenizedDialogPair("frontier023/"+case.key, core.encode_text(case.prompt),
                               [case.target])


def train_wave(core, pairs, wave):
    previous=core.life.cfg.language_full_window
    core.life.cfg.language_full_window=True
    try:
        return core.train_wave_with_neuromodulator_reward(
            pairs,wave_idx=wave,training_modules=MODULES)
    finally:
        core.life.cfg.language_full_window=previous


def train_last_writer(core, case, wave):
    """Observe genuine EOS writer after content, tied to actual B/fixture role."""
    ro = core.dendritic_plateau_readout
    original = ro._learn_readout_token
    captures, writer_tokens = [], []

    @wraps(original)
    def writer(d_nmda, q_norm, target_col, f_mod, auxiliary_logits=None):
        target = ro.col_to_tok[target_col]
        writer_tokens.append(target)
        if target != core.eos_token_id:
            return original(d_nmda,q_norm,target_col,f_mod,auxiliary_logits)
        before = native_matrix(ro)
        result = original(d_nmda,q_norm,target_col,f_mod,auxiliary_logits)
        captures.append({"before":before,"after":native_matrix(ro),
                         "d":d_nmda.detach().clone(),"q":q_norm.detach().clone(),
                         "aux":None if auxiliary_logits is None else auxiliary_logits.detach().clone(),
                         "col":int(target_col),"ids":tuple(ro.col_to_tok),
                         "f_mod":float(f_mod),"stats":dict(result)})
        return result

    tick = int(core.chemistry.tick)
    with hook(ro,"_learn_readout_token",writer):
        result = train_wave(core,[pair(core,case)],wave)
    require(writer_tokens == [case.target,core.eos_token_id] and len(captures)==1,
            "missing or ambiguous native last writer")
    cap = captures[0]
    status = result["pair_training_statuses"]
    require(len(status)==1 and len(status[0]["token_credit_receipts"])==2,
            "missing actual training role receipts")
    receipt = status[0]["token_credit_receipts"][-1]
    require(receipt["target_token_id"] == core.eos_token_id
            and receipt["prefix_ids"] == [case.target]
            and receipt["target_position"] == 1
            and receipt["mesh_event_available"] is True
            and receipt["loss_status"] == "scored", "new STOP credit unavailable")
    require(cap["stats"]["readout_token_updates"] > 0 and cap["f_mod"] > 0
            and bool(cap["d"].count_nonzero()) and cap["aux"] is not None
            and cap["ids"] == tuple(ro.col_to_tok)
            and same_matrix(ro,cap["after"]), "last native writer not realized")
    cap["receipt"] = data_sha256({"native_credit":receipt,"d":cap["d"],
                                 "q":cap["q"],"aux":cap["aux"],"col":cap["col"],
                                 "ids":cap["ids"],"before":cap["before"],"after":cap["after"]})
    emit("stock_writer",case=case.key,ticks=int(core.chemistry.tick)-tick,
         actual_roles=status[0]["token_credit_receipts"],writer_tokens=writer_tokens,
         local_update=cap["stats"]["readout_token_updates"],
         bank_updates=cap["stats"]["bank_token_updates"],
         f_mod=cap["f_mod"],native_credit=cap["receipt"],
         active_readout_tokens=list(cap["ids"]),d_sha=data_sha256(cap["d"]),
         d_nonzero=int(cap["d"].count_nonzero()),q_sha=data_sha256(cap["q"]),
         aux_sha=data_sha256(cap["aux"]))
    return cap


def local_loss(core, cap):
    # Exact regulator's local objective evaluated with captured genuine
    # native drive and auxiliary logits; not a new Mesh-training or free loss.
    before = digest(core)
    with core.evaluation_context():
        ro = core.dendritic_plateau_readout
        require(tuple(ro.col_to_tok)==cap["ids"],"writer vocabulary changed")
        components = ro._readout_components(cap["d"],cap["q"],len(cap["ids"]))
        logits = ro.logit_scale * sum(components.values(),torch.zeros_like(next(iter(components.values()))))
        logits = logits + cap["aux"].to(logits)
        val = float(-logits.log_softmax(0)[cap["col"]])
    require(math.isfinite(val) and digest(core)==before,"native local loss/rollback mismatch")
    return val


def transaction(core, cap, footprint, coefficients, action, *, radius=None):
    """Install a trial image, measure actual read(s), restore complete stock origin."""
    ro = core.dendritic_plateau_readout
    require(same_matrix(ro,cap["after"]), "stock matrix origin mismatch")
    origin = digest(core)
    cache = ro._w_eff_cache
    images, actual_norm = footprint.images(coefficients)
    if radius is not None:
        require(actual_norm <= radius*(1+2e-6)+1e-9, "actual fp32 radius exceeded")
    try:
        with torch.no_grad():
            for name in NAMES:
                getattr(ro,name).copy_(images[name])
            ro._w_eff_cache = None
        require(same_matrix(ro, images),"realized candidate matrix mismatch")
        result = action()
        return result, actual_norm, origin
    finally:
        # The evaluation subtransactions restore all physical/RNG state; the
        # only trial-level changes owned here are these matrices and cache.
        ro = core.dendritic_plateau_readout
        with torch.no_grad():
            for name in NAMES:
                getattr(ro,name).copy_(cap["after"][name])
            ro._w_eff_cache = cache
        if not same_matrix(ro,cap["after"]) or digest(core)!=origin:
            raise RuntimeError("FAIL CLOSED: complete exported trial origin not restored")


def native_trial(core, old_case, new_case, ids, *, reference, wave, seam):
    cap = train_last_writer(core,new_case,wave)
    footprint = NativeFootprint(cap["before"],cap["after"],len(cap["ids"]),cap["col"])
    emit("footprint",**footprint.report())
    origin = digest(core)
    zeros = np.zeros(len(footprint.proposal))
    # Seam mode deliberately measures stability relative to post-side-effect
    # zero-writer state; never call that pre-B retention.
    def observations():
        return observe_train(core,old_case,ids),local_loss(core,cap)
    (zero_rows,zero_loss),_,_ = transaction(core,cap,footprint,zeros,observations)
    if seam:
        reference = zero_rows
    require(reference is not None,"missing fixed old anchor")
    panel,tols = old_panel(old_case,reference,reference,data_sha256(public_rows(reference)))
    anchor = Anchor(panel,tols)
    def raw_metrics(rows,loss):
        p,_ = old_panel(old_case,rows,reference,data_sha256(public_rows(rows)))
        drift = max(abs(a.value-b.value)/t for a,b,t in zip(p.rows,panel.rows,tols))
        return {"old_ratio":drift,"local_stop_loss":loss,"roles":public_rows(rows)}
    emit("zero_writer_control",origin=origin,restored=digest(core)==origin,
         **raw_metrics(zero_rows,zero_loss))
    (stock_rows,stock_loss),stock_norm,_ = transaction(core,cap,footprint,footprint.proposal,observations)
    emit("stock_writer_control",actual_norm=stock_norm,restored=digest(core)==origin,
         **raw_metrics(stock_rows,stock_loss))
    radius = min(.2,float(np.linalg.norm(footprint.proposal)))
    require(radius > 1e-7,"native stock write too small for finite difference")
    policy = Policy(min_radius=min(.001,radius),max_radius=radius,
                    fd_step=min(1e-4,radius/8),max_sweeps=64,max_trials=4)
    call = 0
    def probe(delta):
        nonlocal call
        call += 1
        try:
            (rows,loss),real_norm,owner = transaction(core,cap,footprint,delta,observations,radius=radius)
        except Exception as exc:
            emit("trial_refusal",index=call,reason=str(exc),restored=digest(core)==origin)
            raise
        require(owner==origin and digest(core)==origin,"trial owner not exact")
        receipt = data_sha256({"owner":owner,"rows":public_rows(rows),"loss":loss,
                               "coefficients":delta.tolist()})
        p,_ = old_panel(old_case,rows,reference,receipt)
        m = raw_metrics(rows,loss)
        emit("trial_readback",index=call,coefficients=delta.tolist(),
             actual_norm=real_norm,old_ratio=m["old_ratio"],local_stop_loss=loss,
             role_hashes=[data_sha256(x) for x in public_rows(rows)],
             owner=owner,restored=True)
        return Readback(p,origin,cap["receipt"],loss,True,True)
    decision = decide(anchor,footprint.proposal,probe=probe,origin=origin,
                      new_receipt=cap["receipt"],radius=radius,policy=policy)
    if digest(core)!=origin:
        raise RuntimeError("FAIL CLOSED: trial callback left a different owner")
    emit("decision",**asdict(decision),anchor_scope="same_wave_side_effects_only" if seam else "fixed_pre_B",
         writer_effect_only=True,native_origin_restored=digest(core)==origin)
    if decision.accepted:
        (rows,loss),real_norm,_=transaction(core,cap,footprint,decision.update,observations,radius=radius)
        m=raw_metrics(rows,loss)
        require(m["old_ratio"]<=1 and zero_loss-loss>=policy.min_gain,
                "independent accepted trial readback failed")
        emit("accepted_repeat",actual_norm=real_norm,local_gain=zero_loss-loss,
             owner_restored=digest(core)==origin,**m)
    return cap,footprint,decision


def make_cases(core):
    colors={"A":("black","white"),"B":("purple","orange")}
    objects={"A":(("xylophone","kaleidoscope"),("telescope","accordion")),
             "B":(("hippopotamus","caterpillar"),("typewriter","harmonica"))}
    cases=[]
    for f in ("A","B"):
        for split,objs in zip(("train","heldout"),objects[f]):
            for i,obj in enumerate(objs):
                for color in colors[f]:
                    ids=core.encode_text(color)
                    require(len(ids)==1,"actual BPE target not singleton")
                    prompt=(f"The {obj} is painted {color}. Report its color." if i==0
                            else f"A {color} {obj} sits here. Name its color.")
                    cases.append(Case(f"{f}-{split}-{i}-{color}",f,split,"lexical",
                                      prompt,ids[0],color,f"{f}-{split}-{i}",-1,-1))
    require(len({tuple(core.encode_text(c.prompt)) for c in cases})==16,
            "duplicate actual native prompts")
    return cases


def free_panel(core,cases,ids,stage):
    before=digest(core)
    rows=[]
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            row=free(core,c,ids,cache,recovery=1,release=True,max_tokens=3)
            rows.append(row)
            emit("free",panel=stage,case=c.key,row=row,
                 decoded=core.decode_tokens(row["decision_ids"]))
    require(digest(core)==before,"complete native free panel rollback mismatch")
    return rows


def full_run(assets):
    for name,expected in ASSET_SHA.items():
        path=assets/"data"/"gpt2"/name
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected,
                "missing or wrong public GPT2 assets: "+name)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=SEED,
              cortical_shape=(4,256),speech_representation="coincidence",
              collect_telemetry=False)
    try:
        ids=list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core,ids)
        cases=make_cases(core)
        A=[c for c in cases if c.family=="A"]
        A_train=[c for c in A if c.split=="train"]
        B_train=[c for c in cases if c.family=="B" and c.split=="train"]
        emit("start",mode="fresh_full_native",seed=SEED,vocab=len(ids),
             owner=digest(core),runtime=runtime_source_sha256(),asset_sha=ASSET_SHA)
        initial=free_panel(core,A,ids,"initial_A")
        require(len(A_train)==4,"fixed A train panel changed")
        for wave in range(1,A_WAVES+1):
            tick=int(core.chemistry.tick);start=time.monotonic()
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2]
                    reverse=((wave-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==A_PAIRS,"fixed balanced schedule changed")
            r=train_wave(core,[pair(core,c) for c in schedule],wave)
            emit("A_train",wave=wave,pairs=A_PAIRS,schedule=[c.key for c in schedule],
                 ticks=int(core.chemistry.tick)-tick,updates=r["spiking_token_updates"],
                 dendritic=r["readout_token_updates"],seconds=time.monotonic()-start)
        a=free_panel(core,A,ids,"after_A_three_waves")
        correct=sum(r["exact_eos"] for r in a)
        held_initial={c.key for c,r in zip(A,initial) if c.split=="heldout" and r["exact_eos"]}
        held_final={c.key for c,r in zip(A,a) if c.split=="heldout" and r["exact_eos"]}
        emit("A_gate",exact=correct,total=8,heldout=len(held_final),
             new_heldout=sorted(held_final-held_initial),
             eventful=sum(bool(r["full_rank"] and r["full_rank"][0]["eventful"]) for r in a))
        require(correct==8 and bool(held_final-held_initial),
                "A acquisition gate failed; no B training")
        again=free_panel(core,A,ids,"preB_repeat")
        require(a==again,"same-owner native raw A repeat differs; no B training")
        # Only the first predeclared TRAIN case enters the limited 264-row
        # guard; the remaining A and all heldout cases are evaluation only.
        reference=observe_train(core,A_train[0],ids)
        emit("fixed_pre_B_anchor",case=A_train[0].key,roles=public_rows(reference))
        pin=digest(core);snap=core.export_runtime_state()
        try:
            cap,fp,dec=native_trial(core,A_train[0],B_train[0],ids,
                                    reference=reference,wave=4,seam=False)
            free_panel(core,cases,ids,"stock_one_B_pair")
            if dec.accepted:
                def measure():
                    return free_panel(core,cases,ids,"guarded_last_STOP_one_B_pair")
                _,_,_=transaction(core,cap,fp,dec.update,measure,radius=min(.2,float(np.linalg.norm(fp.proposal))))
        finally:
            core.load_runtime_state(snap,remove_missing_attributes=True)
            require(digest(core)==pin,"terminal pre-B owner restore mismatch")
            emit("pre_B_restore",exact=True,owner=pin)
        emit("summary",status="one_writer_diagnostic_complete",not_full_B_schedule=True)
    finally:
        core.close()


def fixture_run():
    # Controlled, real physical owner already used by native repository CI.
    # This fixture has a stand-in 32-ID codec and altered cortical parameters.
    # No heldout or A/B acquisition claim is made.
    from nightlab_native_fixtures import owner
    core=owner(761)
    try:
        core.spiking_language_loop.learning_enabled=True
        core.learning_enabled=True
        core.life.learning_enabled=True
        ids=list(core.spiking_language_loop.token_ids)
        check_vocab(core,ids)
        prompt="alpha gives beta query agent"
        case=Case("seam-train-0","seam","train","fixture",prompt,
                  core.encode_text("alpha")[0],"alpha","seam-train-0",-1,-1)
        emit("start",mode="physical_fixture",seed=761,vocab=len(ids),owner=digest(core),
             runtime=runtime_source_sha256(),stand_in_codec=True)
        r=train_wave(core,[pair(core,case)]*2,1)
        emit("fixture_train",pairs=2,updates=r["spiking_token_updates"],dendritic=r["readout_token_updates"])
        pin=digest(core);snap=core.export_runtime_state()
        try:
            native_trial(core,case,case,ids,reference=None,wave=2,seam=True)
        finally:
            core.load_runtime_state(snap,remove_missing_attributes=True)
            require(digest(core)==pin,"fixture terminal restore mismatch")
            emit("fixture_restore",exact=True,owner=pin)
        emit("summary",status="physical_fixture_seam_complete",not_retention_efficacy=True)
    finally:
        core.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture",action="store_true")
    mode.add_argument("--assets",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    try:
        if args.fixture:
            fixture_run()
        else:
            full_run(args.assets)
    except Abstain as exc:
        emit("summary",status="abstained",reason=str(exc),mode=mode_name(args))
        # A failed gate is a real negative result, not a workflow error.
    # Unexpected errors intentionally fail the workflow, never report success.


def mode_name(args):
    return "physical_fixture" if args.fixture else "fresh_full_native"


if __name__=="__main__":
    main()
