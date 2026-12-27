"""Native post-tick raw and effective gate receipt reuse."""
from unittest.mock import patch

import torch

from test_scco_integration import reduced

def test_native_post_gate_reads_one_authoritative_bundle_even_telemetry_disabled():
    c=reduced(91,zones=3,width=32)
    c.learning_enabled=False
    c.life.collect_telemetry=False
    with patch.object(c.chemistry,"f_mod",wraps=c.chemistry.f_mod) as f_mod:
        result=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
        # Advance's fresh chemical bundle plus the post-tick fresh chemical
        # bundle. No standalone third read, no dropped final validation.
        assert f_mod.call_count==2
    assert c.chemistry.tick==1
    assert result.zone_event_frames[0].tick_id==1
