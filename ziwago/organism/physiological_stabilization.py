"""Wave54 opt-in, target-free native AHP or costed calcium feedback, not a decoding policy.

One scoped intervention can act only on awake plastic ticks, from the last
committed cortical calcium/spike observation and current native metabolism.
All thresholds are bounded model-unit hypotheses; no weights, ATP, membrane
voltage, spikes, teacher targets or token scores are written by this module.
"""
import math

MODES = ("observe", "ahp_feedback", "calcium_feedback")
CALCIUM_THRESHOLD = 5.0
LOW_GLOBAL_SPIKE_FRACTION = .01
ATP_FLOOR = .75
ADO_CEILING = .35
AHP_BLOCK_TARGET = .80
CALCIUM_CLEARANCE_SCALE = 8.0
CALCIUM_PUMP_COST = 4.0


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
        """Change an existing physical effector, for one native tick."""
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
        elif self.mode != "calcium_feedback" and fraction > LOW_GLOBAL_SPIKE_FRACTION:
            reason = "activity_hold"
        elif self.mode != "calcium_feedback" and self.last_applied_tick is not None and tick-self.last_applied_tick <= 1:
            reason = "cooldown"
        elif self.mode != "calcium_feedback" and native is not None and native >= AHP_BLOCK_TARGET:
            reason = "native_already_relaxed"
        applied_ahp = reason == "eligible" and self.mode == "ahp_feedback"
        applied_pump = reason == "eligible" and self.mode == "calcium_feedback"
        if applied_ahp:
            ctx["ahp_block"] = AHP_BLOCK_TARGET
            self.last_applied_tick = tick
        if applied_pump:
            # Native clearance and positive pump cost; no calcium assignment.
            # The existing cortical load observer charges actual extra removal.
            if ctx.get("scco_ca_scale", 1.) != 1. or ctx.get("scco_ca_cost", 0.) != 0.:
                raise ValueError("Competing native calcium effector")
            ctx["scco_ca_scale"] = CALCIUM_CLEARANCE_SCALE
            ctx["scco_ca_cost"] = CALCIUM_PUMP_COST
        row = {"mode": self.mode, "tick": tick, "source_tick": source_tick,
               "phase": phase, "plastic": plastic, "chemistry_enabled": chemistry_enabled,
               "prior_active_ca_mean": float(calcium), "prior_spike_count": float(spike_count),
               "global_cell_count": cell_count, "prior_global_spike_fraction": fraction,
               "atp_min": float(atp_min), "ado_max": float(ado_max),
               "energy_threshold": float(energy_threshold), "native_ahp_block": native,
               "reason": reason, "applied": applied_ahp or applied_pump,
               "applied_ahp": applied_ahp, "applied_pump": applied_pump,
               "applied_ahp_block": ctx.get("ahp_block"),
               "applied_ca_scale": float(ctx.get("scco_ca_scale", 1.)),
               "applied_ca_cost": float(ctx.get("scco_ca_cost", 0.))}
        self.rows.append(row)
        return row

    def record_outcome(self, core, out, load):
        """Record actual zone-local removal and cost from the native load owner."""
        row = self.rows[-1]
        if row["tick"] != int(core.chemistry.tick) or "outcomes" in row:
            raise RuntimeError("Invalid Wave54 physical outcome clock")
        zones = []
        for cid in out.active_expert_ids:
            col = core.moe_cortex.columns[cid]
            scale = float(col._mod_ctx.get("scco_ca_scale", 1.))
            unit_cost = float(col._mod_ctx.get("scco_ca_cost", 0.))
            removed = float(getattr(col.pyr, "last_scco_ca_removed", 0.))
            total_load = float(load[cid])
            if not all(_finite(v) and v >= 0 for v in (scale, unit_cost, removed, total_load)):
                raise ValueError("Invalid Wave54 observed pump outcome")
            charged = unit_cost*removed
            if row["applied_pump"] and (scale != CALCIUM_CLEARANCE_SCALE or unit_cost != CALCIUM_PUMP_COST
                                       or charged > total_load+1e-8):
                raise RuntimeError("Costed calcium effector did not reach native physical load")
            zones.append({"zone_id":int(cid),"actual_ca_scale":scale,"unit_cost":unit_cost,
                          "extra_ca_removed":removed,"pump_load":charged,"native_total_load":total_load})
        row["outcomes"] = zones
