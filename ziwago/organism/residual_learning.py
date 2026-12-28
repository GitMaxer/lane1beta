"""Wave61: supervised native windows with past-only residual inputs.

The teacher is unchanged. Record the actual pre-teacher eligibility tensors and
consume the native learning receipt, never synthesize an eligibility update.
"""
import math
from .episodic_residual import ARMS, ResidualBank, BLEND


class ResidualLearningSession:
    def __init__(self, core, bank, arm, *, agreement_gate=False,codec_mode=None):
        if (not isinstance(bank,ResidualBank) or bank.core is not core or not bank.sealed or arm not in ARMS
                or type(agreement_gate) is not bool or agreement_gate and arm!="residual_stored"):
            raise ValueError("Residual learning needs an owner-bound sealed bank")
        if codec_mode not in (None,"audit","qualified") or codec_mode=="qualified" and not agreement_gate:
            raise ValueError("Codec qualification requires agreement-gated teacher")
        self.codec_mode=codec_mode
        self.core=core
        self.residual_bank=bank
        self.arm=arm
        self.agreement_gate=agreement_gate
        self.residual_live={}
        self.rows=[]
        self.pending=None
        self._active=None
        self.closed=False

    def begin(self, core, prefix, pos, *, cortical_learning, hippocampal_learning,
              include_auxiliary_heads, ablation, source_gains):
        from .token_balance import current_training_scope
        if (core is not self.core or self.closed or self.pending is not None or self._active is not None
                or not core.learning_enabled or not core.life.learning_enabled or not core.life.training_active
                or not core.chemistry.is_awake or getattr(core,"_evaluation_depth",0)
                or cortical_learning is not True or hippocampal_learning is not False
                or include_auxiliary_heads is not True or ablation or source_gains is not None
                or self.codec_mode is not None and core.temporal_mode!="normal"
                or current_training_scope(core) is None or type(pos) is not int or pos!=len(self.rows)
                or len(prefix)!=pos or (pos and list(prefix[:-1])!=self.rows[-1]["prefix"])):
            raise RuntimeError("Invalid native residual teacher window")
        self._active=(list(prefix),pos,int(core.chemistry.tick))

    def forward(self, out, prefix, pos, residual):
        if self._active is None or self._active[:2]!=(list(prefix),pos) or self.pending is not None:
            raise RuntimeError("Residual forward lacks exact admission")
        from .trainer_handoff import data_sha256
        frames=tuple(out.zone_event_frames)
        ticks=[int(f.tick_id) for f in frames]
        if (not ticks or ticks!=sorted(set(ticks)) or ticks[0]<=self._active[2]
                or ticks[-1]!=int(self.core.chemistry.tick)):
            raise RuntimeError("Residual forward lacks real ordered physical clock")
        eligibility=[]
        for f in frames:
            a,b=f.mesh_zonal_eligibility,f.mesh_recurrent_eligibility
            if (a is None)!=(b is None):
                raise RuntimeError("Incomplete native eligibility pair")
            if a is not None:
                eligibility.append({"tick":int(f.tick_id),"zonal_sha256":data_sha256(a),
                                    "recurrent_sha256":data_sha256(b)})
        if (not residual or residual["arm"]!=self.arm or abs(residual["norm_before"]-residual["norm_after"])>1e-5
                or (residual["status"]=="applied" and (pos==0 or self.arm=="residual_observe"
                    or not 0<residual["alpha"]<=BLEND or residual["stored_activity"] is None
                    or residual["stored_activity"]["last_tick"]>=ticks[0]))
                or (residual["status"]!="applied" and residual["alpha"]!=0)):
            raise RuntimeError("Invalid residual input intervention")
        if self.codec_mode is not None:
            codec=residual.get("codec",{})
            if (codec.get("mode")!=self.codec_mode or codec["actual"]["input_sha256"]!=data_sha256(out.presented_input)
                    or any(codec["actual"][k]!=codec["selected"][k] for k in codec["actual"])
                    or self.codec_mode=="qualified" and residual["status"]=="applied" and not codec["selected"]["distinct"]):
                raise RuntimeError("Invalid same-history codec receipt")
        if self.agreement_gate:
            from .episodic_residual import agreement_alpha
            if residual.get("agreement_gate") is not True:
                raise RuntimeError("Missing residual agreement provenance")
            base=residual["alpha_unqualified"]
            if base is not None and (residual["agreement_scale"]!=max(0.,residual["residual_cosine"])
                    or residual["alpha"]!=agreement_alpha(base,residual["residual_cosine"])*(residual["codec"]["fraction"] if self.codec_mode=="qualified" else 1.)):
                raise RuntimeError("Invalid residual agreement dose")
        row={"position":pos,"prefix":list(prefix),"residual":dict(residual),"physical_ticks":ticks,
             "eligibility":eligibility,"input_sha256":data_sha256(out.presented_input)}
        self.pending=(out,row)
        self._active=None

    def consume(self, out, prefix, pos, receipt, update):
        if self.pending is None or self.pending[0] is not out:
            raise RuntimeError("Residual receipt must bind exact native forward")
        from .trainer_handoff import data_sha256
        row=self.pending[1]
        if (row["position"]!=pos or row["prefix"]!=list(prefix) or receipt["prefix_ids"]!=list(prefix)
                or row["input_sha256"]!=data_sha256(out.presented_input)):
            raise RuntimeError("Residual teacher receipt mismatch")
        scored=receipt["loss_status"]=="scored"
        native=update or {}
        credited=native.get("mesh_credit_event_ticks",0)
        if type(credited) is not int or not 0<=credited<=len(row["eligibility"]):
            raise RuntimeError("Native eligibility credit exceeds recorded frames")
        if scored and credited!=len(row["eligibility"]):
            raise RuntimeError("Scored native credit disagrees with eligibility frames")
        fields=("mesh_update_norm","readout_applied_delta_norm","temporal_encoder_applied_delta_norm",
                "mesh_vector_encoder_applied_delta_norm","router_credit_ticks","mesh_da_phasic_ticks")
        deltas={k:native.get(k) for k in fields}
        if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<0) for v in deltas.values()):
            raise ValueError("Nonfinite native residual learning receipt")
        row={**row,"loss_status":receipt["loss_status"],"credited_ticks":credited,
             "time_resolved":native.get("mesh_credit_time_resolved",False),"native_update":deltas}
        self.rows.append(row)
        self.pending=None
        return row

    def finish(self, positions):
        if self.closed or self.pending is not None or self._active is not None or len(self.rows)!=positions:
            raise RuntimeError("Incomplete residual learning sequence")
        self.closed=True
        self.residual_live.clear()
