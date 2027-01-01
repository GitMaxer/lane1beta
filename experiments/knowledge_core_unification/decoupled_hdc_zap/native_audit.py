"""Bounded actual tiny Flat CPU audit; no checkpoints or external model.

Run: python -m experiments.knowledge_core_unification.decoupled_hdc_zap.native_audit --native
The controlled fixture has nine registered tokens and author-declared three
role positions. It does NOT test autonomous parsing or full GPT2 vocabulary.
All five arms have independent owner instances, shared initialization within a
seed, the same native lesson schedule and full registered decoder vocabulary.
The HKB is supplied source geometry only; answer/EOS IDs never enter its API.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import random
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np

from .geometry import GeometryComposer, Knowledge, Layout
from .hkb import AcquisitionEvidence, HypothesisBank
from .zap import Chemistry, LearningEvidence, ZoneActivationPattern
from .native import BranchPacket, PacketSet, Trace, digest, scoped_native_readout

SEEDS = (13007, 13009)
ARMS = ("stock", "B", "C", "hybrid", "early_mix")
WIDTH = 256
LAYOUT = Layout()
A_TRAIN = ((0, 2, 4), (1, 3, 4))
A_HELD = ((0, 3, 4), (1, 2, 4))
B_TRAIN = ((0, 3, 5), (1, 2, 5))
B_HELD = ((0, 2, 5), (1, 3, 5))
EPOCHS = {"A": 3, "B": 2}
VOCAB = tuple(range(9))


def prompt(key):
    return "".join(chr(97+i) for i in key)


def target(key, mapping):
    # Only the native teacher and final evaluator see the arbitrary lexical
    # classroom codebook. Source geometry/activation never consume it.
    return mapping[key[0] if key[2] == 4 else key[1]-2]


def _clip(x):
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("native chemistry nonfinite")
    return float(np.clip(x, 0., 1.))


def observed_chemistry(owner):
    q = owner.chemistry
    # ATP/ADO are physical fraction pools. The global neurotransmitter
    # concentration axes admit [0,2] in this Flat, mapped to [0,1] explicitly.
    return Chemistry(energy=_clip(q.zone_atp.mean()), adenosine=_clip(q.zone_ado.mean()),
                     dopamine=_clip(float(q.s.da)/2.), acetylcholine=_clip(float(q.s.ach)/2.))


class SourceProvider:
    """Owner-local HMT source, delayed actual-event feedback, protected memory."""

    def __init__(self, owner, seed, mode):
        self.mode = mode
        self.hmt = owner.vsa_encoder.compile_harmonic_microzones(list(range(6))).flat.copy()
        rng = np.random.default_rng(seed+170)
        self.keys = tuple((rng.permutation(64), rng.choice((-1., 1.), 64).astype(np.float32))
                          for _ in range(3))
        self.composer = GeometryComposer(LAYOUT, WIDTH, 128 if mode in ("hybrid", "early_mix") else WIDTH, seed+990)
        self.zap = ZoneActivationPattern(2, 64, 64, max_active=2, seed=seed+391, pending_limit=32)
        self.bank = HypothesisBank(2, 4, WIDTH, self.composer, activation_policy=self.zap)
        # Offline, protected role-address observations only. Page capacity is
        # identical across B/C/hybrid and the sham; stock has no extra memory.
        for key in A_TRAIN:
            h = self.knowledge(key)
            for zone in range(2):
                result = self.bank.seed(zone, h, self.payload(h), prompt(key), protected=True)
                if not result.accepted:
                    raise RuntimeError("initial source bootstrap rejected")
        self.bank.seal_bootstrap()
        self.protected = {r.record_id for r in self.bank.records}
        self.begin(training=False)

    def begin(self, *, training):
        self.training = bool(training)
        self.state = self.zap.initial_state()
        self.events = []

    def knowledge(self, key):
        if self.mode == "B":
            # External-gate full-content comparator. Signed permutation
            # superposition uses all 64D. Layout slices here are storage
            # transport pieces, NOT separate semantic role fields.
            h = np.sum([self.hmt[i][p] * s for i, (p, s) in zip(key, self.keys)], axis=0)
            return Knowledge.from_vector(h.astype(np.float32), LAYOUT)
        return Knowledge.from_hmt(*(self.hmt[i] for i in key), layout=LAYOUT)

    def payload(self, h):
        return self.composer.compose(h).vector

    def __call__(self, text, query, owner):
        key = tuple(owner.encode_text(text))
        if (len(key) != 3 or key[0] not in (0,1) or key[1] not in (2,3) or key[2] not in (4,5)):
            return None
        h = self.knowledge(key)
        chem = observed_chemistry(owner)
        ctx = query.detach().cpu().contiguous().numpy().astype(np.float32)
        a, self.state = self.zap.step(h, ctx, chem, self.state, remember=self.training)
        # Actual physical study isolates post-CA3 path and sparse page reads;
        # all three role fields stay available. Independent field sparsity is
        # qualified separately by the operator panel, not from author labels.
        rec = self.bank.recall(h, a)
        # If one fact is indexed by two active pages, retain its maximal
        # resonance once, not two copies masquerading as competing contexts.
        distinct=[]; seen=set()
        for r in rec:
            key_identity=(r.knowledge.identity,digest(r.payload))
            if key_identity not in seen:
                seen.add(key_identity); distinct.append(r)
            if len(distinct)==2:
                break
        if self.training:
            self.events.append((int(owner.chemistry.tick), text, h, a))
        return PacketSet(h.identity, tuple(BranchPacket(r.record_id, r.zone, r.score, r.payload) for r in distinct),
                         tuple(a.active_zones), tuple(map(float, a.weights)), rec.operator_calls,
                         a.budget, tuple(map(float,chem.vector)), a.event_id, a.previous_event)

    def feedback(self, key, trace, statuses, *, acquire):
        """Bind ZAP past decision to exact later final-source tag and credit.

        The physical zone mapping is explicitly 0->0,1->1 for this two-column
        recipient. Event evidence only supports local routing/acquisition, not
        correctness or semantic knowledge of the target response. Protect A
        records byte for byte; no replay of held or previous lessons in B.
        """
        h = self.knowledge(key); writes = []; learned = []
        token_credit = statuses[0].get("token_credit_receipts", []) if len(statuses)==1 else []
        scored_positions = {int(r["target_position"]) for r in token_credit
                            if r.get("mesh_event_available") and r.get("loss_status")=="scored"}
        for tick, text, old_h, a in self.events:
            rows = [r for r in trace.physical if r["tick_start"] == tick and r["prompt"] == text]
            if len(rows) != 1 or old_h.identity != h.identity:
                learned.append(dict(event=a.event_id, status="unmatched_native_source", accepted=False)); continue
            r = rows[0]; local = r["mesh_final_zone_counts"]
            if not r["mesh_event"] or r["position"] not in scored_positions or not max(local):
                learned.append(dict(event=a.event_id, status="no_local_scored_final_event", accepted=False)); continue
            zone = int(np.argmax(local))
            # The observation is a true measured source tag, not a label or
            # estimated causal class. Evidence confidence marks observation
            # validity (not learned semantics).
            result = self.zap.learn(a, zone, LearningEvidence(a.event_id, observed=True, local=True))
            learned.append(dict(event=a.event_id, source_tick=tick, observed_zone=zone,
                                final_zone_counts=local, **asdict(result)))
            if acquire:
                protected_before = self.protected <= {x.record_id for x in self.bank.records}
                v = self.bank.acquire(zone, h, self.payload(h), prompt(key),
                                      AcquisitionEvidence(a.event_id, zone, observed=True, local=True,
                                                          protection_passed=protected_before), a)
                writes.append(dict(event=a.event_id, source_tick=tick, observed_zone=zone, **asdict(v)))
        if not self.protected <= {x.record_id for x in self.bank.records}:
            raise RuntimeError("protected previous HKB knowledge changed")
        self.events = []
        return dict(zap_feedback=learned, hkb_writes=writes, bank_digest=self.bank.digest,
                    records=self.bank.record_count, payload_bytes=self.bank.payload_bytes,
                    array_budget_bytes=2*4*(64+WIDTH)*4,
                    zap_parameter_bytes=self.zap.parameter_bytes,
                    operator_parameter_bytes=self.composer.parameter_nbytes,
                    old_hkb_ids_preserved=True)


def _trace(t):
    return dict(ca3=t.ca3, queries=t.queries, readout=t.readout, physical=t.physical,
                provider_ns=t.provider_ns, branch_ns=t.branch_ns,
                token_physical_ticks=sum(r["ticks"] for r in t.physical),
                branch_passes=sum(r["passes"] for r in t.readout),
                status_counts=dict(Counter(r["status"] for r in t.readout)),
                actual_changed_reads=sum(r["base"] != r["effective"] for r in t.readout))


def _check_trace(t):
    for r in t.physical:
        if r["ticks"] <= 0 or r["vocabulary"] != list(VOCAB):
            raise RuntimeError("invalid physical token or truncated decoder vocabulary")
        # Owner actual frame clock may be captured at each full configured
        # window; compare exact frame IDs, rather than deriving from count.
        if [x["tick"] for x in r["frames"]] != list(range(r["tick_start"]+1, r["tick_end"]+1)):
            raise RuntimeError("native token physical frame ledger mismatch")
    for r in t.readout:
        if r["delta"] and r["delta"] > .201 * r["baseline_centered_norm"]+1e-6:
            raise RuntimeError("bounded physical readout contract exceeded")


def _run_free(owner, provider, mode, key, mapping):
    import torch
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    before = capture_native_checkpoint(owner)
    t = Trace.empty()
    if provider is not None:
        provider.begin(training=False)
        bank_before, params_before = provider.bank.digest, digest(provider.zap.parameters)
    start = perf_counter_ns()
    with scoped_native_readout(owner, provider, t, enabled=mode!="stock", early_mix=mode=="early_mix", disposable=True):
        with owner.evaluation_context(strict_content=True):
            q0 = owner.compute_stimulus_vec64(list(key))
            q, poles, _ = owner._prepare_language_query(prompt(key), q0, fast=True,
                                                        hippocampal_learning_override=False)
            q = owner._decoder_query(q, poles)
            ids, support, reason = owner._synthesize_single_beam_from_weights_only(
                q, torch.zeros_like(q), (0,0), max_tokens=3, use_ngrams=False)
            ticks = int(owner.chemistry.tick)-before.tick
            actual = owner.decode_tokens(ids)
            qsha=digest(q)
    if capture_native_checkpoint(owner) != before:
        raise RuntimeError("frozen free-generation rollback leaked")
    if provider is not None and (provider.bank.digest != bank_before or digest(provider.zap.parameters) != params_before):
        raise RuntimeError("held text changed external learned state")
    _check_trace(t)
    expected = target(key, mapping)
    return dict(prompt=prompt(key), tokens=list(map(int, ids)), decoded=actual, expected=expected,
                natural_eos=reason=="learned_eos", finish_reason=reason,
                exact=ids==[expected] and reason=="learned_eos", content=ids==[expected],
                ticks=ticks, elapsed_ns=perf_counter_ns()-start, rollback=True,
                ca3_query=qsha, **_trace(t))


def _train_lesson(owner, provider, mode, key, mapping, wave, stage):
    from ziwago.app.data import TokenizedDialogPair
    t = Trace.empty(); start = perf_counter_ns(); tick = int(owner.chemistry.tick)
    if provider is not None:
        provider.begin(training=True)
    pair = TokenizedDialogPair("decoupled-hdc-source", list(key), [target(key,mapping)])
    with scoped_native_readout(owner, provider, t, enabled=mode!="stock", early_mix=mode=="early_mix", disposable=True):
        stats = owner.train_wave_with_neuromodulator_reward([pair], wave_idx=wave,
            training_modules=("spiking", "dendritic", "hippocampus"))
    ticks = int(owner.chemistry.tick)-tick
    _check_trace(t)
    feedback = provider.feedback(key,t,stats.get("pair_training_statuses", []),acquire=stage=="B") if provider is not None else None
    if ticks <= 0:
        raise RuntimeError("training lesson supplied no physical observation")
    return dict(prompt=prompt(key), ticks=ticks, elapsed_ns=perf_counter_ns()-start,
                updates=int(stats.get("spiking_token_updates",0)),
                dendritic_updates=int(stats.get("readout_token_updates",0)),
                hippocampal_episodes=int(stats.get("hippocampal_episodes_trained",0)),
                physiology_blocked_pairs=int(stats.get("physiology_blocked_pairs",0)),
                feedback=feedback, **_trace(t))


def _localization(rows):
    # Hash collisions of actual pre/after CA3 path with different required
    # classes are diagnostic, NOT unique proof of causality. Distinct HKB
    # payload/evidence remains separately identifiable through branch readout.
    def analyze(items):
        groups={}
        for k,r in items:
            if k:
                groups.setdefault(k,set()).add(int(r["expected"]))
        return dict(unique=len(groups), ambiguous_groups=sum(len(v)>1 for v in groups.values()),
                    covered=sum(bool(k) for k,_ in items))
    raw=[]; ca3=[]; post=[]; packet=[]; branch=[]; effective=[]
    for r in rows:
        raw.append((tuple(x["raw"] for x in r["ca3"]),r))
        ca3.append((tuple(x["ca3"] for x in r["ca3"]),r))
        post.append((r["ca3_query"],r))
        first=next((x for x in r["readout"] if x["position"]==0),None)
        packet.append((tuple(x["payload_sha"] for x in first["paths"]) if first else (),r))
        branch.append((tuple(tuple(y["plateau"] for y in x["tiles"]) for x in first["paths"]) if first else (),r))
        effective.append((first["effective"] if first else "",r))
    return {"pre_ca3":analyze(raw), "post_cleanup":analyze(ca3), "post_ca3_query":analyze(post),
            "hkb_payloads":analyze(packet), "dendritic_profiles":analyze(branch), "effective_readout":analyze(effective)}


def campaign():
    import torch
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    torch.set_num_threads(1)
    groups=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"vocab.json").write_text(json.dumps({chr(97+i):i for i in VOCAB}))
        (root/"merges.txt").write_text("#version: 0.2\n")
        for seed in SEEDS:
            mapping=tuple(map(int,np.random.default_rng(seed+581).permutation([6,7])))
            initial=None; weight=None
            for mode in ARMS:
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                owner=fixture.owner(seed,root)
                owner.ba44_syntax_enabled=True
                owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
                owner.life.cfg.ticks_per_token=4
                owner.life.cfg.language_full_window=True
                first=capture_native_checkpoint(owner)
                w=fixture.weight_sha(owner)
                if initial is None:
                    initial=first; weight=w
                elif first!=initial or w!=weight:
                    raise RuntimeError("native arms do not share exact initial state")
                provider=SourceProvider(owner,seed,mode) if mode!="stock" else None
                g=dict(seed=seed,mode=mode,initial_sha=first.state["runtime_sha256"],weight_sha=w,
                       full_registered_vocabulary=list(VOCAB),stages={},codebook=list(mapping))
                previous={}; wave=0
                for stage,train,held in (("A",A_TRAIN,A_TRAIN+A_HELD),
                                          ("B",B_TRAIN,A_TRAIN+A_HELD+B_TRAIN+B_HELD)):
                    training=[]
                    for repeat in range(EPOCHS[stage]):
                        rng=np.random.default_rng(seed+repeat+(1000 if stage=="B" else 0))
                        for ix in rng.permutation(len(train)):
                            wave+=1
                            training.append(_train_lesson(owner,provider,mode,train[int(ix)],mapping,wave,stage))
                    evaluation=[_run_free(owner,provider,mode,key,mapping) for key in held]
                    successful={r["prompt"] for r in evaluation if r["exact"]}
                    row=dict(training=training,evaluation=evaluation,train_ticks=sum(r["ticks"] for r in training),
                             eval_ticks=sum(r["ticks"] for r in evaluation),
                             exact=sum(r["exact"] for r in evaluation), natural_eos=sum(r["natural_eos"] for r in evaluation),
                             n=len(evaluation), content=sum(r["content"] for r in evaluation),
                             localizations=_localization(evaluation),
                             branch_passes=sum(r["branch_passes"] for r in training+evaluation),
                             native_readout_changes=sum(r["actual_changed_reads"] for r in training+evaluation),
                             no_mesh_event=sum(r["finish_reason"]=="no_mesh_event" for r in evaluation),
                             held_combo_exact=sum(r["exact"] for r in evaluation if r["prompt"] in {prompt(x) for x in (A_HELD if stage=="A" else B_HELD)}),
                             prior_correct_retained=len(previous & successful) if stage=="B" else None,
                             prior_correct=len(previous) if stage=="B" else None)
                    previous=successful
                    if provider is not None:
                        row.update(hkb_records=provider.bank.record_count, hkb_bytes=provider.bank.payload_bytes,
                                   zap_version=provider.zap.parameter_version, old_hkb_preserved=True)
                    g["stages"][stage]=row
                # Causal equal-work first-token contrast at the SAME trained
                # hybrid owner and prompt; no selection by realized response.
                if mode=="hybrid":
                    pair=[]
                    for test_mode in ("hybrid", "early_mix"):
                        pair.append(_run_free(owner,provider,test_mode,B_HELD[0],mapping))
                    x,y=pair
                    a,b=(next((r for r in z["readout"] if r["position"]==0),None) for z in pair)
                    g["paired_first_read"]={"same_ca3":x["ca3_query"]==y["ca3_query"],
                        "matched_first_branch_passes":a is not None and b is not None and a["passes"]==b["passes"],
                        "first_profiles_differ":a is not None and b is not None and a["paths"]!=b["paths"],
                        "first_effective_differs":a is not None and b is not None and a["effective"]!=b["effective"],
                        "raw_runs":pair,"separate_owner_trajectory":False}
                groups.append(g)
            if len({g["weight_sha"] for g in groups if g["seed"]==seed})!=1:
                raise RuntimeError("seed-matched owner weights diverged at birth")
    if len({g["weight_sha"] for g in groups})!=len(SEEDS):
        raise RuntimeError("independent seed panel lacked physical weight diversity")
    summaries={}
    for mode in ARMS:
        rows=[g for g in groups if g["mode"]==mode]
        st={}
        for stage in ("A","B"):
            rs=[g["stages"][stage] for g in rows]
            fields=("train_ticks","eval_ticks","n","exact","natural_eos","content","held_combo_exact","branch_passes","native_readout_changes","no_mesh_event")
            st[stage]={k:sum(r[k] for r in rs) for k in fields}
            if stage=="B":
                st[stage].update(prior_correct=sum(r["prior_correct"] for r in rs),
                                 prior_correct_retained=sum(r["prior_correct_retained"] for r in rs))
        summaries[mode]=st
    ticks=sum(r["train_ticks"]+r["eval_ticks"] for a in summaries.values() for r in a.values())
    paired_ticks=sum(sum(r["ticks"] for r in g["paired_first_read"]["raw_runs"]) for g in groups if "paired_first_read" in g)
    return dict(status="complete_native_diagnostic", origin="actual_cpu_flat", production_enabled=False,
                qualified_native_skills=0, independent_seeds=list(SEEDS), owner_instances=len(groups),
                width=WIDTH, source_scope="author-declared tiny 9-token roles; no autonomous parsing or full-vocab proof",
                metrics=summaries, total_ticks=ticks+paired_ticks, primary_ticks=ticks, paired_ticks=paired_ticks,
                groups=groups)


def main():
    p=argparse.ArgumentParser();p.add_argument("--native",action="store_true");a=p.parse_args()
    if not a.native:
        p.error("explicit --native disposable physical qualification opt-in required")
    print(json.dumps(campaign(),allow_nan=False,separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
