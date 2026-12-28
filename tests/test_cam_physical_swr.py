"""Actual physiological NREM path and strict scope contracts."""
import pytest
from tools.probes.cam_native_phase22 import run, TICKS
from ziwago.research.cam_physical_swr import physical_swr_call_if_scoped, physical_swr_trial


def test_default_callback_has_no_extra_kwargs():
    with physical_swr_call_if_scoped(object(), {}) as options:
        assert options=={}


def test_real_sleep_closed_and_attested_chronological_callbacks():
    r=run(17)
    assert len(r["proved"])==6 and len(r["chronology"])==8
    arms=r["arms"]
    for row in arms.values():
        assert row["after"]["tick"]-row["before"]["tick"]==TICKS
        assert row["sequence_exact"]
    for name in ("unconditioned","unconditioned_scoped"):
        row=arms[name]
        assert not row["scope"] and row["sequence_delta_norm"]==0 and row["apical_delta_norm"]==0
        assert not row["report"]["hippocampus_swr_gate"]["swr_attempted"]
    for name in ("native","chronological","utility"):
        row=arms[name]
        scope=row["scope"][0]
        assert scope["physical_tick"]>row["before"]["tick"]
        assert row["report"]["hippocampus_swr_gate"]["swr_attempt_sample_source"]=="physical_tick"
        assert scope["transition_report"]["accepted"]==len(row["proved_edges"])
        assert row["apical_delta_norm"]>0
    assert len(arms["chronological"]["proved_edges"])==3
    assert len(arms["native"]["proved_edges"])==0


def test_multibout_bound_and_exact_anchor_fail_before_mutation():
    from tools.probes.cam_native_phase6 import _build_forks
    from ziwago.organism_core import ZiwagoOrganism
    from ziwago.research.cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    c,*_=_build_forks(17)
    w=ZiwagoOrganism.__new__(ZiwagoOrganism)
    w.core_organism=c;w.evaluation_depth=0;c.external_sleep_phase_fn=w._on_sleep_phase
    before=_identity(c)
    source=runtime_source_sha256()
    for bound in (0,5,True,1.5):
        with pytest.raises(ValueError,match="Exact bounded"):
            with physical_swr_trial(w,mode="chronological",anchor_sha256=before,
                                    source_sha256=source,disposable=True,max_bouts=bound):
                pytest.fail("Invalid scope admitted")
        assert _identity(c)==before
