"""Read-only actual source tick neurophysiology witness, no parameter change.

Chemistry is taken from the transient exact Mesh chemical frame (applied input)
plus observed post-tick global state. Active column state is a post-tick
snapshot, not a reconstruction of pre-reset voltage or actual effective
threshold; no causal transmitter inference is made from correlation.
"""
from __future__ import annotations
import math,contextlib,functools
from acquired_position_runner import hook
from fresh_source_alias_capture import tensor

STATE_FIELDS=('v_s','v_d','v_a','theta','ca','energy','ado_i','refr','last_i_ff','last_i_fb','last_i_inh_soma','last_i_inh_apical')
CHEM_FIELDS=('da','ne','ach','ht','ox','ado','cort','lactate','ecb','no','h2s','zn','mg')

def req(v,m):
    if not v:raise RuntimeError(m)
@contextlib.contextmanager
def step_trace(core):
    """Capture actual per-pyramidal-pool pre-reset voltage/threshold output.

    Installed only around one original life.tick call. Calls original step
    exactly once with unchanged arguments; no flags or modulator mutation.
    """
    rows={}
    def wrap(original,i):
        @functools.wraps(original)
        def f(g_ampa,g_nmda,g_gaba,i_ext=None,*a,**kw):
            req(i not in rows,"duplicate active pyr step per physical tick")
            inp={k:tensor(v)for k,v in (("g_ampa",g_ampa),("g_nmda",g_nmda),("g_gaba",g_gaba),("i_ext",i_ext),("g_gaba_d",kw.get("g_gaba_d")),("ephaptic_mv",kw.get("ephaptic_mv")))}
            req(not a,"unqualified positional physiology parameters")
            ctl={k:float(kw[k])if kw.get(k)is not None else None for k in ("ach","ne","histamine","nmda_gain","p_rel","vth_shift","gaba_tonic","rate_ceiling","ahp_block","target_rate_scale","calcium_clearance_scale")}
            req(all(v is None or math.isfinite(v)for v in ctl.values()),"actual finite step control scalars")
            out=original(g_ampa,g_nmda,g_gaba,i_ext,*a,**kw)
            actual={k:tensor(getattr(out,k))for k in ("s","v_s_pre_reset","theta_eff","v_s","v_d","v_a","energy","ca")}
            rows[i]=dict(inputs=inp,controls=ctl,outputs=actual)
            return out
        return f
    with contextlib.ExitStack()as stack:
        for i,col in enumerate(core.moe_cortex.columns):
            pool=col.pyr;stack.enter_context(hook(pool,"step",wrap(pool.step,i)))
        yield rows

def capture(core,z,steps=None):
    q=z.chemistry
    chem=None
    if q is not None:
        req(q.tick_id==z.tick_id,"actual physical chemical frame tick")
        def scalars(d):
            v={str(k):float(x)for k,x in d.items()};req(all(math.isfinite(x)for x in v.values()),"actual finite chemistry receipt");return v
        chem=dict(tick=q.tick_id,phase=q.phase,global_state=scalars(q.global_state),zone_state=tensor(q.zone_state),reference_state=scalars(q.reference_state),mesh_phasic_da_enabled=bool(q.mesh_phasic_da_enabled))
    global_after={k:float(getattr(core.chemistry.s,k))for k in CHEM_FIELDS if hasattr(core.chemistry.s,k)}
    req(all(math.isfinite(v)for v in global_after.values()),"post-tick global levels")
    columns=[]
    if steps is not None:req(set(steps)==set(z.active_zone_ids),"actual pyr step/active zone join")
    for i in z.active_zone_ids:
        col=core.moe_cortex.columns[i];pool=col.pyr
        a={k:tensor(getattr(pool,k))for k in STATE_FIELDS}
        step=steps[i]if steps is not None else None
        if step is not None:
            req(step["outputs"]["s"]["sha256"]==tensor(z.spikes_by_zone[i])["sha256"],"actual step spiking output vs physical frame")
        columns.append(dict(zone=int(i),name=str(col.name),state=a,met_gain=float(pool.met_gain),active_only=True,actual_step=step))
    return dict(applied_mesh_chemistry=chem,global_after=global_after,zone_afferents=tensor(z.zone_afferents),active_column_post_state=columns,interpretation="actual applied step controls and NeuronOut pre-reset voltage/effective threshold, separately stored post-tick state; spike count not energy")
