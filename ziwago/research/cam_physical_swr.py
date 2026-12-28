"""Scoped integration of attested SWR selection into a real physiological callback.

The existing NREM admission gate, physical tick, language writer and CA3
plasticity remain native. No requests, ages, energy or ticks are synthesized.
The scope requires a disposable exact owner and does not change default sleep.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

_SCOPE = ContextVar("cam_physical_swr", default=None)


@contextmanager
def physical_swr_trial(wrapper, *, mode, anchor_sha256, source_sha256, disposable=False, max_bouts=1):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.memory.dual_hippocampus import DualHippocampus
    core = wrapper.core_organism
    life = core.life
    hippo = life.hippo
    if (type(wrapper) is not ZiwagoOrganism or type(hippo) is not DualHippocampus
            or type(hippo.episodic) is not Hippocampus
            or mode not in ("native", "chronological", "balanced", "utility")
            or type(max_bouts) is not int or not 1 <= max_bouts <= 4
            or disposable is not True or _SCOPE.get() is not None
            or wrapper.evaluation_depth or core._evaluation_depth or life.training_active
            or not core.learning_enabled or not life.learning_enabled
            or not core.chemistry.is_awake
            or getattr(core, "external_sleep_phase_fn", None) != wrapper._on_sleep_phase
            or not 1 <= len(hippo.episodic.episodes) <= 256
            or hippo.episodic.w_ca3_seq.device.type != "cpu"
            or _identity(core) != anchor_sha256 or runtime_source_sha256() != source_sha256):
        raise ValueError("Exact bounded disposable physiological SWR owner required")
    state = dict(wrapper=wrapper, core=core, hippo=hippo,
                 owner=hippo.episodic, bank=data_sha256(hippo.episodic.episodes),
                 mode=mode, max_bouts=max_bouts, start_tick=int(core.chemistry.tick), rows=[])
    t = _SCOPE.set(state)
    try:
        yield state["rows"]
        if runtime_source_sha256() != source_sha256:
            raise RuntimeError("Physical SWR runtime source changed")
    finally:
        _SCOPE.reset(t)


@contextmanager
def physical_swr_call_if_scoped(wrapper, sample):
    """Only invoked after the unchanged native physiological gate admits SWR."""
    s = _SCOPE.get()
    if s is None or s["wrapper"] is not wrapper:
        yield {}
        return
    from .cam_chronological_replay import ReplayPolicy, chronological_replay_trial
    from ziwago.organism.trainer_handoff import data_sha256
    c = wrapper.core_organism
    h = c.life.hippo
    ch = c.chemistry
    onset = wrapper._last_nrem_transition(ch)
    bout_tick = onset[1] if onset else None
    report_onset = c.life.sleep_report.get("started_tick")
    if (c is not s["core"] or h is not s["hippo"] or h.episodic is not s["owner"]
            or len(s["rows"]) >= s["max_bouts"] or ch.phase != "nrem" or wrapper.evaluation_depth
            or type(bout_tick) is not int or bout_tick != report_onset
            or bout_tick < s["start_tick"] or int(ch.tick) < bout_tick
            or (s["rows"] and bout_tick <= s["rows"][-1]["bout_tick"])
            or c._evaluation_depth or c.life.training_active
            or not c.learning_enabled or not c.life.learning_enabled
            or sample["sample_source"] != "physical_tick"
            or not sample["swr_gates_overlap"] or int(ch.tick) <= s["start_tick"]
            or sample["time_ms"] != float(ch.time_ms)
            or sample["zone_ado_mean"] != float(ch.zone_ado.mean())
            or sample["ach"] != float(ch.s.ach)
            or data_sha256(h.episodic.episodes) != s["bank"]):
        raise RuntimeError("Missing physical NREM or exact resident SWR provenance")
    before = h.episodic.w_ca3_seq.clone()
    row = dict(mode=s["mode"], physical_tick=int(ch.tick), bout_tick=bout_tick,
               bout_number=len(s["rows"])+1, elapsed_nrem_ms=sample["elapsed_nrem_ms"],
               zone_ado=sample["zone_ado_mean"], ach=sample["ach"],
               zone_atp_mean=float(ch.zone_atp.mean()), bank_sha256=s["bank"])
    report = {}
    trial = (nullcontext([]) if s["mode"] == "native" else
             chronological_replay_trial(h.episodic, ReplayPolicy(s["mode"]), disposable=True))
    with trial as selection:
        yield dict(transition_policy="provenance_only", transition_report=report)
    if data_sha256(h.episodic.episodes) != s["bank"]:
        raise RuntimeError("Actual SWR callback changed the resident episode bank")
    row.update(transition_report=dict(report), selection=list(selection),
               sequence_delta_norm=float((h.episodic.w_ca3_seq-before).norm()),
               sequence_before_sha256=data_sha256(before),
               sequence_after_sha256=data_sha256(h.episodic.w_ca3_seq))
    s["rows"].append(row)
