"""Direct FF evidence under the conductances actually observed during a query.

D, A and S propagate signed contributions relative to resting potential with
the same frozen coefficients as the three compartment updates. Other drives
and changes to conductance, threshold or network dynamics are not attributed.
No fitted decay constant or feedback into the neuron.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .cell_contacts import spike_contacts
from ..core.synapse import SPARSE_INPUT_THRESHOLD


@torch.no_grad()
def direct_injection(x, weight, drive, gate, gain, factors):
    """Two descriptions of the same delivered excitatory voltage increment.

    Channel 0 retains individual signed summands. Channel 1 tags the delivered
    positive drive with the direction of the transmitted presynaptic input.
    Both exclude rows with nonpositive drive, including closed PDSR rows.
    """
    idx, terms = spike_contacts(x, torch.ones_like(drive), weight, drive, gate)
    mask = x.abs() > SPARSE_INPUT_THRESHOLD
    if gate is not None:
        mask = mask & gate[0]
    direction = F.normalize(x.masked_fill(~mask, 0), dim=1)
    scale = factors["d_input"] * gain
    if (scale.shape != drive.shape or not torch.isfinite(scale).all() or (scale < 0).any()):
        raise ValueError("Invalid FF voltage gain")
    signal = drive.new_zeros(drive.shape[1], 2, x.shape[1])
    delivered = scale[0, idx, None]
    signal[idx, 0] = terms * delivered
    signal[idx, 1] = direction * (drive[0, idx, None] * delivered)
    return signal


@torch.no_grad()
def advance_trace(state, tick, injection, spikes, factors, cfg):
    """Advance one active column. Read the actual spike rows before reset.

    Time gaps use the same idle law as the neuron's advance_idle. No synthetic
    input is inferred for an unselected cell. The rotated delayed component
    is an observational control and never enters the state.
    """
    if type(tick) is not int or tick < 0 or (state and tick <= state["tick"]):
        raise ValueError("Non-increasing integration tick")
    if (injection.ndim != 3 or not injection.is_floating_point()
            or spikes.shape != (1, len(injection)) or spikes.device != injection.device
            or not torch.isfinite(injection).all() or not torch.isfinite(spikes).all()):
        raise ValueError("Invalid trace injection or spikes")
    def col(k):
        v = factors[k]
        if v.shape != spikes.shape or v.device != injection.device:
            raise ValueError("Wrong per-cell coefficient layout")
        return v.reshape(-1, 1, 1)

    down, reset = col("down"), col("reset")
    if down.dtype != torch.bool or reset.dtype != torch.bool or (down & (spikes[0,:,None,None]>0)).any():
        raise ValueError("Inconsistent soma latch")
    if state:
        d, a, s = state["d"], state["a"], state["s"]
        if any(t.shape != injection.shape or t.device != injection.device for t in (d,a,s)):
            raise ValueError("Integration topology changed")
        elapsed = (tick - state["tick"] - 1) * float(cfg.dt)
        if elapsed:
            d = d * math.exp(-elapsed / float(cfg.tau_d))
            a = a * math.exp(-elapsed / float(cfg.tau_d_apical))
            s = s * math.exp(-elapsed * float(cfg.g_l) / float(cfg.c_m))
    else:
        d = a = s = torch.zeros_like(injection)
    past_d = col("d_keep") * d + col("d_from_s") * s
    next_a = col("a_keep") * a + col("a_from_s") * s
    past = col("s_keep") * s + col("s_from_d") * past_d + col("s_from_a") * next_a
    past = torch.where(down, s, past)
    now = (col("s_from_d") * injection).masked_fill(down, 0)
    next_s = (past + now).masked_fill(reset, 0)
    next_d = past_d + injection
    if any(not t.isfinite().all() for t in (next_d,next_a,next_s)):
        raise ValueError("Non-finite cell trace")
    ids = (spikes[0] > 0).nonzero().flatten()
    state.update(tick=tick, d=next_d, a=next_a, s=next_s)
    return ids, now[ids], past[ids], past[(ids-1) % len(past)]
