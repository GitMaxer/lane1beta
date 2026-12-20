from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ziwago.organism_core import ZiwagoOrganism
from ziwago.memory.hippocampus import SWR_ADENOSINE_THRESHOLD


class _HippoRecorder:
    def __init__(self):
        self.kwargs = None

    def sleep_cycle(self, **kwargs):
        self.kwargs = kwargs
        return {"swr_skipped_reason": None, "replayed": [3]}


def test_swr_gate_uses_measured_local_zone_adenosine_not_sleep_pressure():
    hippo = _HippoRecorder()
    chemistry = SimpleNamespace(
        time_ms=200.0,
        process_s=0.20,
        s=SimpleNamespace(ado=0.20, ach=0.25),
        # The live checkpoint measured mean zonal Ado in 0.329–0.379 during
        # NREM. This value should open the calibrated local gate.
        zone_ado=torch.tensor([0.36, 0.38]),
    )
    life = SimpleNamespace(
        hippo=hippo,
        sleep_report={
            "started_ms": 0.0,
            "hippocampus_swr_gate": {
                "nrem_ticks": 0,
                "adenosine_threshold": SWR_ADENOSINE_THRESHOLD,
                "adenosine_source": "mean_zone_ado",
                "swr_ach_max": 0.40,
                "adenosine_gate_ticks": 0,
                "ach_gate_ticks": 0,
                "joint_gate_ticks": 0,
                "swr_attempted": False,
            },
        },
    )
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.core_organism = SimpleNamespace(chemistry=chemistry, life=life)

    organism._on_nrem_tick()

    assert hippo.kwargs is not None
    assert hippo.kwargs["adenosine"] == pytest.approx(0.37)
    assert hippo.kwargs["ach"] == pytest.approx(0.25)
    monitor = life.sleep_report["hippocampus_swr_gate"]
    assert monitor["adenosine_source"] == "mean_zone_ado"
    assert monitor["last_sample"]["global_ado"] == pytest.approx(0.20)
    assert monitor["last_sample"]["swr_adenosine"] == pytest.approx(0.37)
    assert monitor["joint_gate_ticks"] == 1
