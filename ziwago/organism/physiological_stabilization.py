"""Wave54 opt-in, target-free native AHP feedback, not a decoding policy.

One scoped intervention can act only on awake plastic ticks, from the last
committed cortical calcium/spike observation and current native metabolism.
All thresholds are bounded model-unit hypotheses; no weights, ATP, membrane
voltage, spikes, teacher targets or token scores are written by this module.
"""
import math

MODES = ("observe", "ahp_feedback")
CALCIUM_THRESHOLD = 5.0
LOW_GLOBAL_SPIKE_FRACTION = .01
ATP_FLOOR = .75
ADO_CEILING = .35
AHP_BLOCK_TARGET = .80


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class PhysiologicalStabilizer:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("Invalid Wave54 physiological mode")
        self.mode = mode
        self.rows = []
        self.last_applied_tick = None

    def apply(self, ctx, *, phase, tick, source_tick, calcium, spike_count, cell_count,
              atp_min, ado_max, energy_threshold, plastic, chemistry_enabled):
        """Change only the existing AHP receptor effector, for one native tick."""
        native = ctx.get("ahp_block")
        if (type(tick) is not int or tick < 1 or type(source_tick) is not int or source_tick < 0
                or type(cell_count) is not int or cell_count <= 0
                or type(plastic) is not bool or type(chemistry_enabled) is not bool
                or not all(_finite(v) and v >= 0 for v in
                           (calcium, spike_count, atp_min, ado_max, energy_threshold))
                or spike_count > cell_count or atp_min > 1 or energy_threshold > 1
                or (native is not None and (not _finite(native) or not 0 <= native <= 1))):
            raise ValueError("Invalid Wave54 physical observation")
        fraction = spike_count/cell_count
        reason = "eligible"
        if phase != "awake" or not plastic or not chemistry_enabled:
            reason = "nonplastic_or_chemistry_off"
        elif source_tick != tick-1:
            reason = "stale_observation"
        elif atp_min < ATP_FLOOR or atp_min <= energy_threshold or ado_max > ADO_CEILING:
            reason = "energy_hold"
        elif calcium < CALCIUM_THRESHOLD:
            reason = "calcium_below_gate"
        elif fraction > LOW_GLOBAL_SPIKE_FRACTION:
            reason = "activity_hold"
        elif self.last_applied_tick is not None and tick-self.last_applied_tick <= 1:
            reason = "cooldown"
        elif native is not None and native >= AHP_BLOCK_TARGET:
            reason = "native_already_relaxed"
        applied = reason == "eligible" and self.mode == "ahp_feedback"
        if applied:
            ctx["ahp_block"] = AHP_BLOCK_TARGET
            self.last_applied_tick = tick
        row = {"mode": self.mode, "tick": tick, "source_tick": source_tick,
               "phase": phase, "plastic": plastic, "chemistry_enabled": chemistry_enabled,
               "prior_active_ca_mean": float(calcium), "prior_spike_count": float(spike_count),
               "global_cell_count": cell_count, "prior_global_spike_fraction": fraction,
               "atp_min": float(atp_min), "ado_max": float(ado_max),
               "energy_threshold": float(energy_threshold), "native_ahp_block": native,
               "reason": reason, "applied": applied, "applied_ahp_block": ctx.get("ahp_block")}
        self.rows.append(row)
        return row
