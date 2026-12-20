"""Opt-in experimental calibration, never selected by the production driver."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class SensoryCalibration:
    center_basal: bool = False
    rise_cap_ms: float = 20.
    ff_gain: float = 1.
    def __post_init__(self):
        if type(self.center_basal) is not bool:
            raise ValueError('center_basal must be bool')
        if not math.isfinite(self.rise_cap_ms) or not 1 <= self.rise_cap_ms <= 20:
            raise ValueError('rise cap outside [1,20] ms')
        if not math.isfinite(self.ff_gain) or not 1 <= self.ff_gain <= 8:
            raise ValueError('FF gain outside [1,8]')

    def apply_fresh(self, core):
        """Apply once to a fresh host, before capturing the initial state."""
        if int(core.chemistry.tick) != 0:
            raise ValueError('requires fresh host')
        cols=core.moe_cortex.columns
        if any(getattr(c, '_scco_sensory_calibrated', False) for c in cols):
            raise ValueError('calibration already applied')
        for c in cols:
            c.dendrite.center_basal_drive=self.center_basal
            c.pyr.basal_rise_cap_ms=self.rise_cap_ms
            c.ff_layer_gain=c.ff_layer_gain*self.ff_gain
            c._scco_sensory_calibrated=True
