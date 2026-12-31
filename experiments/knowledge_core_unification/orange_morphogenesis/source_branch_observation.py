"""Experimental detached same-tick branch observation on true sending cells.
Only cells with actual source mass from final zonal Mesh winners contribute.
Requires live tick match; never reads an earlier frame from current columns.
No M vector or cue admitted as a feature, no decoder mapping or runtime hook.
"""
import numpy as np
import torch

def source_branch_observation(frame,columns,column_ticks,global_tick):
    if type(global_tick)is not int or frame.tick_id!=global_tick:raise ValueError('stale physical observation')
    mass=frame.cell_source_mass;spikes=frame.spikes_by_zone;src=frame.mesh_final_source;activity=frame.mesh_activity
    if mass is None or spikes.ndim!=3 or spikes.shape[1]!=1 or mass.shape!=(len(columns),spikes.shape[2]) or src.shape!=activity.shape or src.shape!=(1,spikes.shape[2]):raise ValueError('missing bounded physical provenance')
    if src.dtype not in (torch.int32,torch.int64) or bool(((src<-2)|(src>=len(columns))).any()) or not bool(torch.isfinite(spikes).all() and torch.isfinite(mass).all() and (mass>=0).all() and torch.isfinite(activity).all() and (activity>=0).all()) or bool(((mass>0)&(spikes[:,0]<=0)).any()):raise ValueError('invalid sending-cell mass')
    k=columns[0].dendrite.k;out=mass.new_zeros((len(columns),2*k))
    for j,c in enumerate(columns):
        true=(activity[0]*(src[0]==j)).sum()
        if not bool(torch.isclose(mass[j].sum(),true,rtol=2e-5,atol=2e-6)):raise ValueError('inconsistent final winner mass')
        ids=(mass[j]>0).nonzero().flatten()
        if not ids.numel():continue
        if j not in frame.active_zone_ids or int(column_ticks[j])!=global_tick or c.dendrite.k!=k:raise ValueError('stale physical branch owner')
        v=c.dendrite.branch_v;plateau=c.dendrite.plateau
        if v.shape!=(1,mass.shape[1],k) or plateau.shape!=v.shape or not bool(torch.isfinite(v).all() and torch.isfinite(plateau).all()):raise ValueError('malformed same-tick branch evidence')
        # Volts above -70mV normalized by native 60mV branch factor;
        # plateau occupancy is a separate actual local physical channel.
        m=mass[j,ids];out[j,:k]=m@((v[0,ids].to(m)+70.)/60.)
        out[j,k:]=m@(plateau[0,ids]>0).to(m)
    if not bool(torch.isfinite(out).all()):raise ValueError('nonfinite branch observation')
    return out.detach().float().cpu().numpy().copy()
