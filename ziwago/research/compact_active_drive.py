"""Research-only exact active-column drive without full effective W materialization."""
from __future__ import annotations
import torch
from ziwago.core.synapse import SPARSE_INPUT_THRESHOLD

def compact_active_drive(owner,x):
    """Isolated CompactOnlySynapse owner, no borrow-drive-buffer contract."""
    owner._guard();s=owner.syn;state=owner.state;s._validate_drive_input(x)
    if x.dtype!=torch.float32 or x.device.type!="cpu" or x.ndim!=2:raise ValueError("unsupported compact active input")
    active=(x.abs()>SPARSE_INPUT_THRESHOLD).any(0);n=int(active.sum());full=s.n_pre
    if n==0:return torch.zeros(x.shape[0],s.n_post,dtype=x.dtype),0
    if full<32 or n>=int(.35*full):return s.drive(x),full
    idx=active.nonzero().flatten();a=x.index_select(1,idx);a=torch.where(a.abs()>SPARSE_INPUT_THRESHOLD,a,torch.zeros_like(a))
    mask=s.mask.index_select(1,idx);w=s.w_slow.index_select(1,idx).add_(s.w_fast.index_select(1,idx)).mul_(mask)
    if len(state.indices):
        columns=state.indices%full;rows=state.indices//full
        take=active[columns]&s.mask.flatten()[state.indices]
        rr=rows[take];cc=torch.searchsorted(idx,columns[take]);updated=w[rr,cc].clone().mul_(state.values[take])
        w.mul_(state.active[idx][None,:]);w[rr,cc]=updated
    else:w.mul_(state.active[idx][None,:])
    w.mul_(s.stp_gain)
    return a@w.T,n
