"""One serial owner for the changing cortical, language and physiological state.

The stream cursor and both layers of organism state form a single commit.
Frozen capture/reduce remains independent and cannot overwrite this lineage.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from collections import Counter
from dataclasses import dataclass
from itertools import islice
import hashlib
import os
import random
import time

import numpy as np
import torch

from tools.scalable_assess import live_fingerprints, wake_residency
from tools.scalable_deferred import Deferred
from tools.scalable_margin import Exposure, exposure_counts, describe as describe_margin
from tools.scalable_reduce import device_for
from ziwago.app.data import TokenizedDialogPair
from ziwago.app.scalable_corpus import Record
from ziwago.cognition.language.event_address import address, locate
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism_core import ZiwagoOrganism


FORMAT = "zsl-live-1"

# These revisions used compatible live schemas. All other basis fields,
# including the tokenizer and initial weights, must still match.
LIVE_SOURCE = "88ea9338e75e836bf23a33deb44b483bd4a76a93c0ea1d1ba9ef9c04c41c38a2"
COMPATIBLE_PARENTS = {
    "c46bf6e10901cb7b4c24b7970d9db71c638659432f12dc8cfdc118c7b7b27e93": "credit_provenance_prediction",
    "ab38580d38312c936b57aa72fd8f6a2b10a5ae496b437355b7c7a7d7dc42282b": "explicit_generation_adaptation_policy",
    "84c1fff4387bc0f7f86775120da60be17c0f55bd9ee0a14b10050638cb75586b": "optional_onset_address_and_sleep_provenance",
    "4219a7eb9994d4fe5fac88e7c4cd14d1422c1d94176a4a5fb9f171a4036b3a90": "bounded_context_gather_and_bank_buffers",
    "69b29a215443d1935129a03bef4c3aadee550a62539b3ce250e94deb269134ea": "optional_decoder_selectivity_and_projector_residency",
    "8a309612624c192fe850ff32f94bb6526e2525dad25bf8586b2017baeee29ea7": "tick_fisher_shared_observation_and_receipts",
    "c437cc6a7aeeae8b77bf487bb4d5079d96e4bdb785d29060e41a74d99ec07cb7": "shared_observation_and_receipts",
}


def check_basis(previous, current):
    if previous == current:
        return False
    if (previous["source"] not in COMPATIBLE_PARENTS or current["source"] != LIVE_SOURCE
            or dict(previous, source=current["source"]) != current):
        raise ValueError("The live configuration, tokenizer, source code or initial weights changed")
    return True


def extended_source(path, size, saved):
    """Hash a growing file in one pass. Appending must preserve row boundaries."""
    remaining = saved.get("source_bytes", 0)
    if not 0 < remaining < size:
        raise ValueError("An extension needs a known original size and additional rows")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while remaining:
            data = stream.read(min(remaining, 1 << 20))
            if not data:
                raise ValueError("Corpus truncated during extension")
            digest.update(data)
            remaining -= len(data)
        if digest.hexdigest() != saved["source"] or not data.endswith(b"\n"):
            raise ValueError("The original corpus must be intact and end at a newline")
        for data in iter(lambda: stream.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


@contextmanager
def writer(directory):
    """Keep simultaneous writers out. The OS releases the lock on process exit."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "live.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory / "live.pt"


def build(io, cfg):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.random.default_generator.manual_seed(seed)
    owner = ZiwagoOrganism(
        root=io.voice.ROOT, auto_load_checkpoint=False, workers=1, cpu_threads=1,
        seed=seed, cortical_shape=(cfg["columns"], cfg["width"]),
        speech_representation=cfg["representation"],
        integration_config=IntegrationConfig(language_full_window=True))
    core = owner.core_organism
    for column in core.moe_cortex.columns:
        column.dendrite.center_basal_drive = True
    loop = core.spiking_language_loop
    loop.stop_on_zonal_event = cfg["first_event"]
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    loop.validate_online_learning()
    return owner


@dataclass(frozen=True)
class Window:
    pair: TokenizedDialogPair
    row: Record
    offset: int
    next_cursor: tuple[int, int]

    @property
    def positions(self):
        return len(self.pair.response_ids) + int(self.pair.is_final)


def windows(io, core, source, chunk, cursor, part):
    """Keep only one decoded record plus the caller's bounded group.

    The cursor is the end of the last *complete* training row. A continuation
    resumes by re-reading that next row, with the same preceding BPE window.
    """
    for row in io.records(source, split="train", start=cursor):
        reached = False
        parts = io.episodes(core, row, chunk, start_part=part)
        for index, (cue, targets) in enumerate(parts, start=part):
            reached = True
            final = targets[-1] == core.eos_token_id
            pair = TokenizedDialogPair(
                f"{row.key}/{row.cursor}/{index}", core.encode_text(cue),
                targets[:-1] if final else targets,
                is_continuation=index > 0, is_final=final,
                event_address=address(row, index * chunk))
            # Only the role learner may see both complete texts, and only
            # after local learning has admitted the final window.
            yield Window(pair, row, index * chunk, (row.cursor, 0) if final else (cursor, index + 1))
        if not reached:
            raise ValueError("Saved window lies outside the next training record")
        cursor, part = row.cursor, 0
    if part:
        raise ValueError("Missing continuation at the saved cursor")


def index_committed(io, core, source, plan, progress):
    """Reattach only verified train addresses to a legacy live branch.

    Stage metadata for the active buffers only, without retaining corpus
    examples. No future target or held-out row contributes a sensory site.
    """
    if io.digest(source) != plan["source"]:
        raise ValueError("Cannot address a different corpus")
    pending = {}
    for kind, entries in (
        ("queued", core.life.replay),
        ("episode", (e[5] for e in core.life.hippo.episodic.episodes if len(e) > 5)),
    ):
        for data in entries:
            if isinstance(data, dict) and (r := data.get("learning_receipt")):
                pending.setdefault(r["pair_id"], []).append((kind, r))
    staged, count, cursor, unmatched = [], 0, (0, 0), []
    if progress["positions"]:
        for w in windows(io, core, source, plan["chunk"], 0, 0):
            pair = w.pair
            targets = pair.response_ids + ([core.eos_token_id] if pair.is_final else [])
            identity = core._training_pair_id(pair)
            if identity not in pending and pair.source_dataset not in pending and len(unmatched) < 3:
                unmatched.append((w.row.cursor, w.offset, identity))
            # Early deferred receipts used the exact source/window locator
            # instead of the digest of that locator and both BPE sequences.
            legacy = pending.pop(pair.source_dataset, [])
            if any(kind != "queued" or not r.get("deferred") for kind, r in legacy):
                raise ValueError("Unexpected legacy ID outside deferred replay")
            for kind, r in pending.pop(identity, []) + legacy:
                pos = r["target_position"]
                if (not 0 <= pos < len(targets) or r["target_token_id"] != targets[pos]
                        or list(r["prefix_ids"]) != targets[:pos]
                        or (kind == "episode" and pos != len(targets)-1)):
                    raise ValueError("Stored credit does not match the committed prefix")
                fields = locate(pair.event_address, pos, episode_end=pos == len(targets)-1)
                if any(k in r and r[k] != value for k, value in fields.items()):
                    raise ValueError("Conflicting event address")
                staged.append((kind, r, fields, identity))
            cursor = w.next_cursor
            count += w.positions
            if count >= progress["positions"]:
                break
    if pending or count != progress["positions"] or cursor != (progress["cursor"], progress["part"]):
        raise ValueError(f"Unverified frontier {cursor} at {count} vs {progress['cursor']}/"
                         f"{progress['part']} at {progress['positions']}. Pending "
                         f"{len(pending)} IDs, first {list(pending)[:3]} matched {len(staged)}, "
                         f"unmatched source windows {unmatched}")
    counts = dict(episode=0, queued=0, onsets=0, positions=count, legacy_deferred=0)
    for kind, r, fields, identity in staged:
        if r["pair_id"] != identity:
            r["legacy_pair_id"], r["pair_id"] = r["pair_id"], identity
            counts["legacy_deferred"] += 1
        r.update(fields)
        counts[kind] += 1
        counts["onsets"] += int(kind == "episode" and bool(fields.get("cue_sites")))
    return counts


def clock(core):
    chem = core.chemistry
    if chem.tick != core.moe_cortex.global_clock_tick:
        raise RuntimeError("Physiology and cortex diverged")
    return dict(tick=chem.tick, phase=chem.phase, time_ms=chem.time_ms,
                atp=float(chem.zone_atp.mean()), pressure=chem.process_s,
                pending=len(core.life.replay), evicted=core.life.replay_evictions,
                replayed=core.life.replay_events, updates=core.spiking_language_loop.total_updates)


def fingerprints(core, io):
    weights = live_fingerprints(core, io.voice.fingerprint)
    readout = core.dendritic_plateau_readout
    weights.update(dendritic=io.voice.fingerprint(readout.w_dend_out),
                   ca3=io.voice.fingerprint(readout.w_ca3_attractors, readout.w_ca3_sdr),
                   onset=io.voice.fingerprint(core.w_stimulus_to_onset))
    axis = getattr(core.spiking_language_loop, "decoder_axis", None)
    if axis is not None:
        weights["decoder_axis"] = io.voice.fingerprint(axis)
    return weights


def calibration(io, profile, parent, state):
    """A fixed transform can only be installed at its original commit."""
    data = io.load(profile)
    if (data["format"] != "sll-common-1" or data["split"] != "train"
            or data["parent"] != io.digest(parent) or data["basis"] != state["plan"]["basis"]
            or data["clock"] != state["clock"] or data["positions"] != state["progress"]["positions"]
            or not 2 <= data["fresh"] <= data["observed"] <= data["positions"]
            or "decoder_axis" in state["weights"]):
        raise ValueError("Calibration must use this exact uncalibrated training parent")
    total = data["total"]
    if (total.shape != (data["basis"]["features"],) or total.dtype != torch.float64
            or not torch.isfinite(total).all() or total.norm() == 0):
        raise ValueError("Invalid training direction")
    return (total / total.norm()).float(), dict(profile=io.digest(profile), parent=data["parent"],
            fresh=data["fresh"], observed=data["observed"], groups=len(data["groups"]))


def column_state(core):
    """Last physical sample per column, not a population average across a wave."""
    fields = ("spike_fraction", "soma_threshold_gap_mean", "soma_voltage_pre_reset_p99",
              "threshold_eff_mean", "basal_input_mean", "metabolic_conductance_mean",
              "local_energy_mean", "local_ado_mean", "gaba_conductance_mean", "release_probability")
    return [{key: col.last_phase1_stats.get(key) for key in fields}
            for col in core.moe_cortex.columns]


@contextmanager
def resident_projector(loop, device):
    """Keep the original host allocation and stage W until the next boundary.

    Only the 516-vector and vocabulary-sized scores/errors cross per token.
    No sleep, snapshot, vocabulary resize or speculative branch in this scope.
    """
    if device.type == "cpu":
        yield {}
        return
    host = loop.w_projector
    if host.device.type != "cpu" or host.shape != (loop.d_features, len(loop.token_ids)):
        raise RuntimeError("Need the complete CPU-owned decoder")
    start = time.perf_counter()
    weights = host.to(device)
    stats = dict(device=str(device), staged_bytes=host.nbytes, written_bytes=0,
                 upload_seconds=time.perf_counter()-start)
    initial = weights._version
    updates = loop.total_updates
    loop.w_projector = weights
    try:
        yield stats
        if loop.w_projector is not weights or len(loop.token_ids) != host.shape[1]:
            raise RuntimeError("The live vocabulary or resident decoder was replaced")
        if weights._version != initial:
            start = time.perf_counter()
            host.copy_(weights)
            stats.update(written_bytes=host.nbytes, download_seconds=time.perf_counter()-start)
        stats.update(updates=loop.total_updates-updates,
                     peak_allocated=torch.cuda.max_memory_allocated(device),
                     peak_reserved=torch.cuda.max_memory_reserved(device))
    finally:
        loop.w_projector = host


class Stream:
    def __init__(self, a, io, path, owner, plan, progress, saved_debt=None):
        self.a, self.io, self.path, self.owner = a, io, path, owner
        self.core = owner.core_organism
        self.plan, self.p = plan, progress
        self.log = io.voice.record
        self.device = device_for(a.device)
        self.projector_device = (self.device if a.projector_device == a.device
                                 else device_for(a.projector_device))
        self.previous = fingerprints(self.core, io)
        self.last_save = None
        self._wake_scope = ExitStack()
        self._resident = None
        self.debt = Deferred(progress, saved_debt)
        self.exposure = Exposure() if not progress["positions"] else None
        self.started = time.perf_counter()
        self.initial = dict(clock=clock(self.core), positions=progress["positions"],
                            recovered=self.debt.stats["recovered"], silent=progress["silent"])

    def clock(self):
        return clock(self.core)

    @property
    def replay_room(self):
        life = self.core.life
        return life.cfg.replay_capacity - len(life.replay)

    def expired(self):
        return bool(self.a.seconds and time.perf_counter()-self.started >= self.a.seconds)

    def summarize(self):
        elapsed = time.perf_counter()-self.started
        positions = self.p["positions"]-self.initial["positions"]
        ticks = self.clock()["tick"]-self.initial["clock"]["tick"]
        recovered = self.debt.stats["recovered"]-self.initial["recovered"]
        silent = self.p["silent"]-self.initial["silent"]
        self.log(stage="live_end", clock=self.clock(), progress=self.p, seconds=elapsed,
                 exposure=self.exposure.summary() if self.exposure else None,
                 credited_per_second=(self.clock()["updates"]-self.initial["clock"]["updates"])/elapsed,
                 columns=column_state(self.core),
                 ticks=ticks, ticks_per_second=ticks/elapsed, new_positions=positions,
                 new_positions_per_second=positions/elapsed, new_eventless=silent,
                 recovered=recovered, debt=self.debt.stats, budget_reached=bool(self.expired()))

    def save(self, reason):
        self.end_residency(reason)
        c, p = self.core, self.p
        stat = self.a.source.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.source_stat:
            raise RuntimeError("Input file changed during the live transaction")
        stamp = clock(c)
        initial = self.initial["clock"]
        queued = sum(stamp[k]-initial[k] for k in ("pending", "evicted", "replayed"))
        if queued != stamp["updates"]-initial["updates"]:
            raise RuntimeError("Sleep replay flow does not balance against live SLL updates")
        if self.a.replay_policy == "preserve" and stamp["evicted"] != initial["evicted"]:
            raise RuntimeError("A replay item was evicted despite reserved capacity")
        marker = (p["wave"], stamp["tick"], p["cycles"], p["turns"], p["eof"],
                  p.get("sleep_pending", False), self.debt.stats["unlocated"],
                  self.debt.stats["attempts"])
        if self.last_save == marker:
            return
        t = time.perf_counter()
        now = fingerprints(c, self.io)
        changed = [key for key in now if self.previous.get(key) != now[key]]
        # All GPU-resident wave buffers have returned to their owning tensors.
        # Write synchronously while no learning or generation can run.
        payload = dict(
            format=FORMAT, plan=self.plan, progress=p, clock=stamp, weights=now,
            exposure=self.exposure.export(p["positions"], stamp["updates"]) if self.exposure else None,
            sleep_every=self.a.sleep_every, deferred=self.debt.export(), replay_policy=self.a.replay_policy,
            revisit_windows=self.a.revisit_windows,
            sleep_on_backlog=self.a.sleep_on_backlog,
            outer=self.owner.export_v19_state(), runtime=c.export_runtime_state(reuse_tensors=True))
        pages = None
        if self.a.bank_pages:
            from tools.scalable_pages import pack
            pages = pack(self.path, payload, c.dendritic_plateau_readout.output_capacity_block)
        self.io.atomic(self.path, payload, replace_owned=self.a.resume or self.last_save is not None)
        self.previous, self.last_save = now, marker
        self.log(stage="commit", reason=reason, progress=p, clock=stamp, changes=changed, debt=self.debt.stats,
                 bytes=self.path.stat().st_size, pages=pages, seconds=time.perf_counter()-t)

    def consolidate(self, reason, *, reserve=0):
        self.end_residency("sleep")
        c, p = self.core, self.p
        before = clock(c)
        p["sleep_pending"] = True
        if self.expired():
            self.save("sleep_due")
            return False
        if c.chemistry.is_awake:
            self.save("before_sleep")
        self.log(stage="sleep_begin", reason=reason, clock=before, wave=p["wave"])
        t = time.perf_counter()
        result = self.owner.sleep_cycle(wave_idx=p["wave"], requested=c.chemistry.is_awake,
                                        max_ticks=self.a.sleep_budget)
        after = clock(c)
        finished = result["completed"]
        if finished:
            if "cortical_sws_consolidation" not in result or "cortical_rem_sprouting" not in result:
                raise RuntimeError("Sleep ended without the organism's SWS and REM callbacks")
            p["cycles"] += 1
            p["new_deferred_windows"] = 0
            p["last_sleep_wave"] = p["wave"]
            p["sleep_pending"] = False
        self.log(stage="sleep_end", completed=finished, wave=p["wave"], clock=after,
                 ticks=after["tick"]-before["tick"], budget=result["budget_ticks"],
                 seconds=time.perf_counter()-t, replayed=after["replayed"]-before["replayed"],
                 tagged=result.get("cortical_tagged_replay"),
                 swr=result.get("hippocampus_swr_cortical_write"),
                 swr_skip=result.get("hippocampus_sleep", {}).get("swr_skipped_reason"),
                 sws=result.get("cortical_sws_consolidation"),
                 rem=result.get("cortical_rem_sprouting"))
        self.save("after_sleep" if finished else "paused_sleep")
        if finished:
            self.service(reserve)
        return finished

    def service(self, reserve=0):
        previous = self.core.chemistry.tick
        if self.a.replay_policy == "preserve" and not self.p["eof"]:
            reserve = max(reserve, self.plan["chunk"]+1)
        if not self.a.revisit_windows or self.a.reply_only or not self.debt.q:
            return
        with resident_projector(self.core.spiking_language_loop, self.projector_device) as stats:
            self.debt.service(self, windows, reserve)
        if stats:
            self.log(stage="revisit_residency", **stats)
        if self.core.chemistry.tick != previous:
            self.save("revisit")

    def end_residency(self, reason):
        if self._resident is None:
            return
        stats, self._resident = self._resident, None
        self._wake_scope.close()
        if stats:
            self.log(stage="projector_release", reason=reason, **stats)

    def wake(self, batch):
        a, c, p = self.a, self.core, self.p
        pairs = [window.pair for window in batch]
        start = clock(c)
        t = time.perf_counter()
        if self._resident is None:
            self._resident = self._wake_scope.enter_context(
                resident_projector(c.spiking_language_loop, self.projector_device))
            if self._resident:
                self._resident["from_wave"] = p["wave"]+1
        projector = self._resident
        if projector:
            projector["through_wave"] = p["wave"]+1
        with wake_residency(c, self.device, a.ordered) as residency:
            report = self.owner.train_wave_with_neuromodulator_reward(
                pairs, wave_idx=p["wave"]+1, training_modules="joint",
                query_preparation_mode=self.plan["cfg"]["query_preparation_mode"],
                mesh_recovery_extra_windows=self.plan["cfg"]["recovery"])
        status = report["pair_training_statuses"]
        expected = sum(w.positions for w in batch)
        observed = sum(len(s["token_credit_receipts"]) for s in status)
        if (len(status) != len(pairs) or observed != expected
                or report["physiology_blocked_pairs"]):
            # Never checkpoint a partly executed group as a complete stream step.
            self.log(stage="interrupted_wave", committed=False, wave=p["wave"]+1,
                     positions=observed, expected=expected, clock=clock(c),
                     blocked=report["physiology_blocked_pairs"])
            raise RuntimeError("Incomplete wave. Resume the last commit with a shorter wake interval")
        # A completed position may have no SLL credit. Preserve its exact
        # source address without treating it as a new training example.
        unscored = []
        decisions, mistakes = Counter(), []
        scored_loss = 0.0
        start_cursor, deferred = p["cursor"], 0
        for window, receipt in zip(batch, status, strict=True):
            bits = 0
            pair = window.pair
            targets = pair.response_ids + ([c.eos_token_id] if pair.is_final else [])
            for pos, (token, credit) in enumerate(zip(
                    targets, receipt["token_credit_receipts"], strict=True)):
                if (credit["target_position"] != pos or credit["target_token_id"] != token
                        or credit["event_position"] != window.offset+pos
                        or credit["event_id"] != pair.event_address["event_id"]
                        or credit["pair_id"] != receipt["pair_id"]):
                    raise RuntimeError("Language credit does not match the current training window")
                if self.exposure:
                    result = self.exposure.apply(credit)
                    decisions[result] += 1
                    if result == "wrong_after_credit":
                        mistakes.append((window.row.cursor, credit["event_position"], token,
                                         credit["predicted_before_update"]))
                if credit["loss_status"] == "scored":
                    scored_loss += credit["loss"]
                else:
                    unscored.append((window.row.cursor, window.offset + pos, credit["loss_status"]))
                    if credit["loss_status"] == "eventless":
                        bits |= 1 << pos
            self.debt.add(start_cursor, window, self.plan["chunk"], bits, p["cycles"]+1)
            if bits:
                p["new_deferred_windows"] = p.get("new_deferred_windows", 0) + 1
            deferred += bits.bit_count()
            start_cursor = window.next_cursor[0]
        if deferred != report["spiking_eventless_tokens"]:
            raise RuntimeError("Eventless receipt count does not match the joint wave")
        scored = observed - len(unscored)
        # The owner already registers complete, unfragmented replies. For
        # longer replies bind the original pair once, never a partial answer
        # against a synthetic continuation prompt. No raw text in the cursor.
        for window, receipt in zip(batch, status, strict=True):
            pair, row = window.pair, window.row
            admitted = receipt["training_status"] in ("partially_trained", "fully_trained")
            if not pair.is_continuation:
                p["role_credit"] = True
            p["role_credit"] = p.get("role_credit", False) and admitted
            if pair.is_continuation and pair.is_final and p["role_credit"]:
                ontology = self.owner.emergent_ontology
                before = len(ontology.schema_records)
                roles = ontology.register_training_pair(row.prompt, row.answer)
                report["schema_records_added"] += len(ontology.schema_records) - before
                if roles:
                    c.role_filler_binder.register_emergent_stdp_bindings(roles)
                    report["role_bindings_registered"] += len(roles)
            if pair.is_final:
                p.pop("role_credit", None)
        p["wave"] += 1
        p["cursor"], p["part"] = batch[-1].next_cursor
        p["records"] += sum(pair.is_final for pair in pairs)
        p["positions"] += observed
        p["silent"] += report["spiking_eventless_tokens"]
        self.log(stage="learn", wave=p["wave"], windows=len(pairs), progress=p, debt=self.debt.stats,
                 decisions=dict(decisions), repeated_error_end_position_target_prediction=mistakes,
                 clock=clock(c), ticks=c.chemistry.tick-start["tick"], seconds=time.perf_counter()-t,
                 positions=observed, eos_targets=report["eos_targets_trained"],
                 scored=scored, mean_scored_loss=scored_loss/scored if scored else None,
                 unscored_end_byte_position_reason=unscored,
                 zonal=report["spiking_zonal_event_tokens"], columns=column_state(c),
                 recovered_in_dwell=report["spiking_recovered_tokens"],
                 winners=report["spiking_mesh_winner_tokens"], silent=report["spiking_eventless_tokens"],
                 extra_windows=report["spiking_recovery_extra_windows"],
                 modules=report["module_updates"], status=report["pair_training_status_counts"],
                 rows=report["readout_token_updates"], role_bindings=report["role_bindings_registered"],
                 schemas=report["schema_records_added"], role_errors=report["role_pair_decode_errors"],
                 applied_W=report["spiking_readout_applied_delta_norm_sum"],
                 applied_E=report["spiking_mesh_vector_encoder_applied_delta_norm_sum"],
                 applied_T=report["spiking_temporal_encoder_applied_delta_norm_sum"],
                 mesh_update=report["synaptic_mesh_update_norm_sum"], residency=residency,
                 projector={k:projector[k] for k in ("device","from_wave","through_wave") if k in projector})

    def ready(self):
        c = self.core
        return c.chemistry.is_awake and c.life.modulator_bundle(c)["f_mod"] > 0

    def reserve_batch(self, batch):
        """Bound outstanding real credits without guessing the next winner rate."""
        if self.a.replay_policy == "fifo":
            return len(batch)
        need = batch[0].positions
        if need > self.core.life.cfg.replay_capacity:
            raise ValueError("One window exceeds the replay bank. Reduce --chunk on a new stream")
        while self.replay_room < need:
            room = self.replay_room
            if not self.consolidate("replay_capacity", reserve=need):
                return 0
            if self.replay_room <= room and self.replay_room < need:
                self.log(stage="paused", reason="sleep_freed_no_capacity", room=room, need=need)
                return 0
        room = self.replay_room
        for i, window in enumerate(batch):
            room -= window.positions
            if room < 0:
                self.log(stage="split_wave", windows=i, deferred=len(batch)-i, room=self.replay_room)
                return i
        return len(batch)

    def advance(self):
        try:
            self._advance()
        finally:
            # A failed run cannot publish a partly trained group. Restore
            # the owner even if the outstanding device copy cannot be read.
            self.end_residency("exit")

    def _advance(self):
        a, p, c = self.a, self.p, self.core
        if p.get("sleep_pending") or not self.ready():
            if not self.consolidate("resume_or_closed_gate"):
                return
        else:
            self.service()
        stream = windows(self.io, c, a.source, self.plan["chunk"], p["cursor"], p["part"])
        start, buffered = p["wave"], []
        while not a.reply_only and not p["eof"] and (not a.waves or p["wave"]-start < a.waves):
            if self.expired():
                self.save("time_budget")
                return
            if not self.ready():
                self.save("plasticity_gate_closed")
                self.log(stage="paused", reason="plasticity_gate_closed", clock=clock(c))
                return
            batch = buffered
            batch.extend(islice(stream, self.plan["group_size"]-len(batch)))
            if not batch:
                p["eof"] = True
                break
            count = self.reserve_batch(batch)
            if not count or self.expired() or not self.ready():
                self.save("before_next_wave")
                return
            buffered = batch[count:]
            self.wake(batch[:count])
            due = a.sleep_every and p["wave"]-p["last_sleep_wave"] >= a.sleep_every
            backlog = (a.sleep_on_backlog
                       and p.get("new_deferred_windows", 0) >= a.revisit_windows)
            if due or backlog or not self.ready():
                reason = "scheduled" if due else ("revisit_backlog" if backlog else "physiology")
                if not self.consolidate(reason):
                    return
            elif (p["wave"] % a.save_every == 0
                  and not (a.finish_cycle and a.waves and p["wave"]-start == a.waves)):
                # The final scheduled sleep publishes its own before_sleep
                # commit with identical weights and the pending phase bit.
                self.save("interval")
        if a.finish_cycle and (p["wave"] > p["last_sleep_wave"] or c.life.replay or self.debt.q):
            if not self.consolidate("end_of_session"):
                return
        self.save("end_of_stream" if p["eof"] else "wave_limit")
        for prompt in a.prompt:
            if self.expired():
                self.log(stage="reply_deferred", reason="time_budget")
                return
            if not c.chemistry.is_awake and not self.consolidate("before_reply"):
                return
            # An explicit user turn continues the same physiology. The generated
            # answer is never passed back as a supervised training target.
            reply_cfg = dict(self.plan["cfg"], release_adaptation=not a.retain_adaptation)
            response = self.io.voice.generate(c, prompt, reply_cfg, a.limit, continuous=True)
            p["turns"] += 1
            self.save("reply")
            self.log(stage="reply", turn=p["turns"], clock=clock(c), **response)
            loop = c.spiking_language_loop
            if (response["ids"] and loop.last_spike_nonzero
                    and loop.architecture_id == "mesh-coincidence-v1-64x2-history"):
                self.log(stage="last_projection", turn=p["turns"], selected=response["ids"][-1],
                         **describe_margin(loop.decoder_input(loop.last_features),
                                           loop.w_projector, loop.token_ids))


@torch.no_grad()
def run(a, io):
    with writer(a.directory) as path:
        if path.exists() != a.resume:
            raise ValueError("Use --resume only with an existing live.pt, or choose a fresh directory")
        stat = a.source.stat()
        state = io.load(path) if a.resume else None
        if state is not None and "bank_pages" in state:
            a.bank_pages = True
        if state is not None and state["format"] != FORMAT:
            raise ValueError("Incompatible live snapshot")
        saved = state["plan"] if state else {}
        source = extended_source(a.source,stat.st_size,saved) if a.extend else io.digest(a.source)
        if state is not None and not a.extend and saved["source"] != source:
            raise ValueError("Source changed. Only an explicit append with --extend is supported")
        if a.sleep_every is None:
            a.sleep_every = state.get("sleep_every", 0) if state else 0
        if a.replay_policy is None:
            a.replay_policy = state.get("replay_policy", "preserve") if state else "preserve"
        for k, default in dict(seed=42,width=256,columns=2,recovery=6,group_size=4,chunk=64).items():
            if getattr(a,k) is None:
                setattr(a,k,saved.get("cfg",{}).get(k,saved.get(k,default)))
        if a.revisit_windows is None:
            a.revisit_windows = state.get("revisit_windows", a.group_size) if state else a.group_size
        if a.sleep_on_backlog is None:
            a.sleep_on_backlog = state.get("sleep_on_backlog", False) if state else False
        if a.sleep_on_backlog and not a.revisit_windows:
            raise ValueError("Backlog scheduling needs a nonzero revisit budget")
        if a.group_size < 1 or a.chunk < 2 or not 0 <= a.recovery <= 16:
            raise ValueError("Expected a positive group size, chunk >= 2 and recovery in [0,16]")
        cfg = io.protocol(a)
        if a.event_recall or saved.get("cfg",{}).get("query_preparation_mode") == "addressed":
            cfg["query_preparation_mode"] = "addressed"
        owner = build(io, cfg)
        c = owner.core_organism
        try:
            if a.sleep_budget and a.sleep_budget > c.life.cfg.max_sleep_ticks:
                raise ValueError("Sleep budget exceeds the organism limit")
            plan = dict(source=source, source_bytes=stat.st_size, cfg=cfg, group_size=a.group_size,
                        chunk=min(a.chunk, c.dendritic_plateau_readout.max_pos-1),
                        basis=io.signature(c,cfg))
            if plan["chunk"] < 2:
                raise ValueError("Positional window cannot fit an intermediate fragment")
            progress = dict(cursor=0,part=0,wave=0,records=0,positions=0,silent=0,sleep_pending=False,
                            last_sleep_wave=0,cycles=0,turns=0,eof=False)
            if state is not None:
                if dict(saved,source=source,source_bytes=stat.st_size,basis=plan["basis"]) != plan:
                    raise ValueError("The live configuration or corpus changed")
                migration = check_basis(saved["basis"], plan["basis"])
                c.load_runtime_state(state.pop("runtime"))
                owner.load_v19_state(state.pop("outer"))
                progress = state["progress"]
                if a.extend:
                    progress["eof"] = False
                    io.voice.record(stage="extend", previous=saved["source"], current=source)
            stream = Stream(a,io,path,owner,plan,progress, state.get("deferred") if state else None)
            if state is not None and (state["clock"] != clock(c) or state["weights"] != stream.previous
                                      or c.spiking_language_loop.token_ids != sorted(c._id_to_token_raw)):
                raise RuntimeError("Restored clocks, replay, vocabulary or learned weights differ")
            stream.source_stat = stat.st_size, stat.st_mtime_ns
            if state is not None and state.get("exposure") is not None:
                stream.exposure = Exposure(**state["exposure"])
                stream.exposure.export(progress["positions"], state["clock"]["updates"])
            if state is not None and migration:
                parent = saved["basis"]["source"]
                stream.log(stage="source_migration", before=parent,
                           after=LIVE_SOURCE, kind=COMPATIBLE_PARENTS[parent])
            if a.index_events:
                if state is None or a.extend:
                    raise ValueError("Event indexing needs an unchanged live parent")
                counts = index_committed(io, c, a.source, plan, progress)
                seen, taught = exposure_counts(io, state, a.source, reconstruct=True)
                verified = Exposure(seen, taught)
                if stream.exposure and (stream.exposure.observed != seen or stream.exposure.credited != taught):
                    raise ValueError("Replayed credits differ from stored target counts")
                stream.exposure = stream.exposure or verified
                stream.log(stage="event_migration", exposure=stream.exposure.summary(), **counts)
                stream.save("indexed_events")
            if a.recover_addresses:
                stream.debt.restore_addresses(stream, a.recover_addresses, windows, saved["basis"]["source"])
                stream.save("recovered_addresses")
            if a.selectivity_profile:
                axis, info = calibration(io, a.selectivity_profile, path, state)
                c.spiking_language_loop.set_decoder_axis(axis)
                progress["selectivity"] = info
                stream.log(stage="decoder_calibration", **info)
                stream.save("decoder_calibration")
            stream.log(stage="live_start", resumed=a.resume, plan=plan, progress=progress,
                       replay_policy=a.replay_policy, replay_capacity=c.life.cfg.replay_capacity,
                       sleep_on_backlog=a.sleep_on_backlog,
                       replay_interval_ms=c.life.cfg.replay_interval_ms,
                       debt=stream.debt.stats, revisit_windows=a.revisit_windows, seconds_budget=a.seconds,
                       clock=clock(c), device=a.device, projector_device=a.projector_device,
                       ordered=a.ordered, save_every=a.save_every,
                       sleep_every=a.sleep_every, sleep_budget=a.sleep_budget or c.life.cfg.max_sleep_ticks,
                       finish_cycle=a.finish_cycle, generation_limit=a.limit, waves=a.waves)
            stream.advance()
            stream.summarize()
        finally:
            c.close()
