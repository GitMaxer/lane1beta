"""Exact bounded single-level checkpoint/activation memory plan, offline only.

Model: each nonempty segment retains one start snapshot; all start snapshots
may coexist at peak, and only one segment's recomputed activation block is
live at a time. Every step is recomputed once, no multilevel revolve optimum
or claim that a native snapshot is differentiable. Inputs are explicit byte
estimates measured by the caller, not GPU capacity or allocator guarantees.
"""
from __future__ import annotations


def segmented_checkpoint_plan(activation_bytes, snapshot_bytes, *, budget_bytes=None):
    a=tuple(activation_bytes); s=tuple(snapshot_bytes); n=len(a)
    if (not 0<n<=64 or len(s)!=n or any(type(x) is not int or x<0 for x in (*a,*s))
            or budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes<0)):
        raise ValueError('require equal bounded nonnegative integer byte vectors and optional budget')
    prefix=[0]
    for value in a:prefix.append(prefix[-1]+value)
    # The maximum activation block of every possible segmentation equals
    # one of these interval sums. Fixing this cap reduces the rest to a DAG
    # shortest path with additive persistent snapshot bytes.
    caps=sorted({prefix[j]-prefix[i] for i in range(n) for j in range(i+1,n+1)})
    best=None
    for cap in caps:
        cost=[None]*(n+1);count=[0]*(n+1);prev=[None]*(n+1);cost[0]=0
        for j in range(1,n+1):
            chosen=None
            for i in range(j-1,-1,-1):
                if prefix[j]-prefix[i]>cap:break
                if cost[i] is None:continue
                rank=(cost[i]+s[i],count[i]+1,i)
                if chosen is None or rank<chosen:chosen=rank
            if chosen is not None:cost[j],count[j],prev[j]=chosen
        if cost[n] is None:continue
        starts=[];j=n
        while j:
            i=prev[j];starts.append((i,j));j=i
        starts.reverse()
        max_block=max(prefix[j]-prefix[i] for i,j in starts)
        peak=cost[n]+max_block
        rank=(peak,count[n],tuple(starts))
        if best is None or rank<best[0]:best=(rank,cost[n],max_block,starts)
    if best is None:raise RuntimeError('no partition for finite activation vectors')
    rank,persistent,max_block,segments=best
    assert persistent==sum(s[i] for i,j in segments)
    assert max_block==max(sum(a[i:j]) for i,j in segments)
    peak=rank[0]
    return dict(schema='single_level_checkpoint_plan.v1',steps=n,segments=[{'start':i,'end_exclusive':j,'snapshot_bytes':s[i],'activation_bytes':prefix[j]-prefix[i]} for i,j in segments],
                modeled_peak_bytes=peak,persistent_snapshot_bytes=persistent,max_active_segment_bytes=max_block,one_segment_peak_bytes=s[0]+sum(a),
                extra_forward_steps=n,budget_bytes=budget_bytes,budget_feasible=(None if budget_bytes is None else peak<=budget_bytes),
                objective='minimum modeled peak; then fewest segments',full_runtime_or_GPU_memory_claimed=False)
