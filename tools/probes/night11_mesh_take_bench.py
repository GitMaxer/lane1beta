"""One-thread CPU singleton winner lookup, exact owner evidence."""
import copy
import json
import statistics
import time

import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


def reference(spikes, final_source, targets, weights):
    zones=spikes.shape[0]
    selected=(final_source[:,targets]==torch.arange(
        zones,device=spikes.device).view(1,zones,1,1)).permute(1,0,2,3)
    return (spikes.clamp(0,1).unsqueeze(-1)*selected.to(spikes.dtype)
            *weights.unsqueeze(1)).contiguous().mean(dim=1)



def candidate_take(spikes, final_source, targets, weights):
    """Batched winner-gated mean, preserving the original per-edge order.

    final_source -1 (silence) and -2 (recurrence) never select a zone.
    The contiguous [zone,batch,population,edge] layout is retained before
    averaging, as in the previous stack-of-zones implementation.
    """
    zones = spikes.shape[0]
    if (spikes.device.type == "cpu" and spikes.shape[1] == 1
            and type(final_source) is torch.Tensor and type(targets) is torch.Tensor
            and final_source.shape == (1, spikes.shape[2])
            and final_source.device == targets.device == spikes.device
            and final_source.layout == targets.layout == torch.strided
            and targets.dtype == torch.long and targets.ndim == 3
            and targets.shape[0] == zones):
        # A singleton batch needs a flat lookup into its one source row.
        # take retains the target shape, index order and negative-index
        # semantics without general batched advanced indexing. No arithmetic
        # or singleton mean is reassociated; larger batches and CUDA stay
        # on the old path.
        selected = (torch.take(final_source[0], targets) == torch.arange(
            zones, device=spikes.device).view(zones, 1, 1)).unsqueeze(1)
    else:
        selected = (final_source[:, targets] == torch.arange(
            zones, device=spikes.device).view(1, zones, 1, 1)).permute(1, 0, 2, 3)
    contributions = (spikes.clamp(0.0, 1.0).unsqueeze(-1)
                     * selected.to(spikes.dtype)
                     * weights.unsqueeze(1)).contiguous()
    return contributions.mean(dim=1)


def measured(fns,reps,calls):
    values=[[],[]]
    for rep in range(reps):
        order=(0,1) if rep%2==0 else (1,0)
        for i in order:
            start=time.perf_counter()
            for step in range(calls):
                fns[i](rep,step)
            values[i].append((time.perf_counter()-start)*1000/calls)
    med=[statistics.median(v) for v in values]
    return dict(raw_ms=values,median_ms=med,speedup=med[0]/med[1],
                reps=reps,calls_per_rep=calls)


def main():
    g=torch.Generator().manual_seed(7); z,p,k=16,1024,4
    a=mc.CorticalSynapticMesh(z,p,seed=12,connections_per_source=k)
    b=copy.deepcopy(a)
    candidate=candidate_take
    owner_original=mc._zonal_winner_eligibility
    gates=torch.zeros(z);gates[0]=.6;gates[7]=.4
    events=[]
    for _ in range(12):
        x=torch.zeros(z,1,p)
        x[0]=torch.rand(1,p,generator=g)<.05
        x[7]=torch.rand(1,p,generator=g)<.05
        events.append(x)
    receipts=[]
    try:
        for tick in range(5):
            mc._zonal_winner_eligibility=reference
            left=a.integrate(events[tick],gates,None,tick,capture_eligibility=True)
            mc._zonal_winner_eligibility=candidate
            right=b.integrate(events[tick],gates,None,tick,capture_eligibility=True)
            row=(data_sha256(mc.export_runtime_tree(left)),data_sha256(mc.export_runtime_tree(a)))
            assert row==(data_sha256(mc.export_runtime_tree(right)),data_sha256(mc.export_runtime_tree(b)))
            receipts.append(row)
        f=right.final_source;t=a.zone_targets;w=a.zone_connection_weights
        args=(events[1],f,t,w)
        assert data_sha256(reference(*args))==data_sha256(candidate(*args))
        kernel=measured([lambda r,i:reference(*args),lambda r,i:candidate(*args)],8,20)
        def run(m,fn,rep,step):
            mc._zonal_winner_eligibility=fn
            m.integrate(events[step],gates,None,5+rep*12+step)
        owner=measured([lambda r,i:run(a,reference,r,i),lambda r,i:run(b,candidate,r,i)],8,12)
        assert data_sha256(mc.export_runtime_tree(a))==data_sha256(mc.export_runtime_tree(b))
    finally:
        mc._zonal_winner_eligibility=owner_original
    print(json.dumps(dict(geometry=[z,1,p,k],threads=torch.get_num_threads(),
          observed_spike_rate=float(torch.stack(events).mean()),active_zones=[0,7],
          kernel=kernel,owner=owner,paired=receipts,
          final_state_sha=data_sha256(mc.export_runtime_tree(a))),sort_keys=True))


if __name__=='__main__':
    main()
