"""Experimental Flat bridge. Scoped to one synchronous, disposable CPU owner."""
from __future__ import annotations

import hashlib
import json

import torch

import native
import run as field338
from binding import EventBinding, retry
from native import EOS, hook, require
from tools.probes.native_full_vocab_retention import (
    Case, observe_rank, verify_recovered_rollout,
)


def emit(stage, **fields):
    print("EP339 "+json.dumps(dict(stage=stage, **fields), separators=(",", ":"),
                             sort_keys=True, allow_nan=False), flush=True)


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


class Session:
    """One current source. No read across a missing teacher event or a source change."""

    def __init__(self, core, prompt, bank, encode, training, mode, feedback="live", rescue="ordinary"):
        self.core = core
        self.loop = core.spiking_language_loop
        require(getattr(self.loop, "decoder_axis", None) is None, "foreign projection")
        self.training, self.rescue = training, rescue
        sense = field338.sense
        self.sense = lambda: sense(core, prompt, bank, encode, training)
        field, self.sources, dirs = self.sense()
        require(len(dirs) <= 1, "single occurrence only")
        source = dirs[0] if dirs else None
        self.field = field338.Session(field, feedback)
        self.binding = EventBinding(source, mode)
        self.paths = []

    def current(self):
        _, now, dirs = self.sense()
        require(now == self.sources and self.core.spiking_language_loop is self.loop,
                "changed role, pole or owner")
        return dirs[0] if dirs else None

    def begin(self, core, prefix, pos, call):
        require(core is self.core and len(self.paths) == pos == len(prefix), "foreign step")
        b = self.binding
        source = self.current()
        b.begin()
        life = core._require_life()
        present = life.present
        windows = []

        def observe(owner, x, *args, **kwargs):
            require(owner is core and len(windows) < 2, "foreign or extra window")
            angle = 0.
            if windows:
                require(not windows[0]["event"] and kwargs.get("token_event_at_start") is False,
                        "not an ordinary recovery boundary")
                if not self.training and b.phase == 1 and not b.broken and source is not None:
                    x, angle = retry(x, self.current(), self.rescue)
            result = present(owner, x, *args, **kwargs)
            frames = result.zone_event_frames
            masks = [self.loop._final_zonal_source_mask(f) for f in frames]
            windows.append(dict(drive=fingerprint(x), norm=float(x.norm()), angle=angle,
                                ticks=[f.tick_id for f in frames],
                                spikes=sum(int((f.spikes_by_zone > 0).sum()) for f in frames),
                                winners=sum(int(m.sum()) for m in masks),
                                mesh=[fingerprint(f.mesh_activity) for f in frames],
                                event=any(bool(m.any()) for m in masks)))
            return result

        with hook(life, "present", observe):
            if b.broken:
                # A teacher may still supply a prefix after an unavailable decision.
                # No release, no advancement and no source-specific binding thereafter.
                with hook(core, "_language_apical_context", lambda *a, **k: None):
                    result = call()
                rec = dict(pos=pos, prefix=list(prefix), event=bool(self.loop.last_spike_nonzero))
            else:
                result, rec = self.field.step(core, prefix, pos, call)
        event = rec["event"]
        require(windows and event == any(w["event"] for w in windows), "event mismatch")
        logits = result[0]["spiking"] if self.training else result[1]
        x = self.loop.last_features
        read = b.apply(x)
        if event:
            require(logits.shape == (50257,) and torch.isfinite(logits).all()
                    and torch.equal(read @ self.loop.w_projector, logits), "physical W read")
        else:
            require(not bool(read.count_nonzero()), "nonzero absent event")
        rec.update(phase=b.phase, broken=b.broken, windows=windows,
                   mask=None if b.mask is None else fingerprint(b.mask),
                   physical=fingerprint(x), read=fingerprint(read),
                   scores=fingerprint(logits) if event else None)
        self.paths.append(rec)
        return result, rec

    def step(self, core, prefix, pos, call):
        with hook(self.loop, "decoder_input", self.binding.apply):
            return self.begin(core, prefix, pos, call)


def train(core, items, labels, bank, encode, wave, mode):
    """Reuse the 0338 native CA3 writer and actual exposure ledger verbatim."""
    loop = core.spiking_language_loop
    learn = loop.learn
    sessions = []
    original = field338.Session
    sense = field338.sense
    active = []

    def prompt_receipt(owner, prompt, *args, **kwargs):
        require(not active, "overlapping teacher requests")
        active.append(prompt)
        return sense(owner, prompt, *args, **kwargs)

    def factory(field, arm):
        require(arm == "live", "unexpected teaching field")
        with hook(field338, "Session", original), hook(field338, "sense", sense):
            session = Session(core, active.pop(), bank, encode, True, mode)
        require(session.sources and session.binding.source is not None, "unqualified training")
        sessions.append(session)
        return session

    def credit(*args, **kwargs):
        session = sessions[-1]
        session.current()
        b = session.binding
        row = session.paths[-1]
        before = b.calls
        with hook(loop, "decoder_input", b.apply):
            result = learn(*args, **kwargs)
        row["credit_calls"] = b.calls-before
        require(row["credit_calls"] == (2 if row["event"] else 0), "read/transpose missing")
        b.finish(row["event"])
        return result

    with hook(field338, "emit", emit), hook(field338, "Session", factory), \
            hook(field338, "sense", prompt_receipt), hook(loop, "learn", credit):
        field338.teach(core, items, labels, bank, encode, wave)
    require(len(sessions) == len(items) and all(not s.binding.waiting for s in sessions),
            "missing training receipt")


@torch.no_grad()
def measure(core, ids, cache, labels, trial, bank, encode, mode, feedback="live", rescue="ordinary"):
    """Read a genuine greedy rollout. Only the evaluator sees the expected answer."""
    prompt = trial.prompt
    scored = []
    tick = int(core.chemistry.tick)
    # The stock verifier needs a dummy diagnostic reference, never sent to the speaker.
    ref = Case("probe", "probe", "probe", "probe", prompt, 0, "", "probe", 0, 0)
    with core.evaluation_context(external_backup_cache=cache):
        session = Session(core, prompt, bank, encode, False, mode, feedback, rescue)
        dist = core._language_token_distribution
        b = session.binding

        def query(q, prefix, pos, *a, **k):
            if b.waiting:
                b.finish(session.paths[-1]["event"])
            result, _ = session.begin(core, prefix, pos, lambda: dist(q, prefix, pos, *a, **k))
            scored.append(result[1].detach().clone())
            return result

        with hook(session.loop, "decoder_input", b.apply), hook(core, "_language_token_distribution", query), \
                observe_rank(core, ref, ids, 1) as (ranks, receipts):
            out = core.pure_neural_generate_response(prompt, max_tokens=3, use_ngrams=False,
                beam_width=1, branch_factor=1, mesh_recovery_extra_windows=1,
                release_adaptation=True, query_preparation_mode="native")
        b.finish(session.paths[-1]["event"])
        end = int(core.chemistry.tick)
        checked = verify_recovered_rollout(core, ref, out, receipts, start_tick=tick, end_tick=end,
                                           max_tokens=3, recovery=1, release=True)
        for path, receipt, rank in zip(session.paths, receipts, ranks, strict=True):
            require(path["event"] == receipt["eventful"], "unverified event")
            path.update(winner=receipt["raw_eos"]["winner_token_id"],
                        eos_margin=receipt["raw_eos"]["eos_margin"],
                        actual_read=rank["feature_sha256"])
        if trial.answer and len(scored) >= 2 and session.paths[1]["event"]:
            session.paths[1]["repeat_minus_eos"] = float(
                scored[1][labels[trial.answer[0]]] - scored[1][EOS])
        decisions = list(out["selected_decoder_decision_token_ids"])
        text = out["pure_weight_generated_response"]
        finish = out["generation_finish_reason"]
    require(int(core.chemistry.tick) == tick, "evaluation clock drift")
    return dict(key=trial.key, prompt=prompt, expected=[labels[w] for w in trial.answer]+[EOS],
                ids=decisions, output=text, finish=finish, paths=session.paths, sources=session.sources,
                receipt=checked["observed_receipt_sha256"], ticks=end-tick)
