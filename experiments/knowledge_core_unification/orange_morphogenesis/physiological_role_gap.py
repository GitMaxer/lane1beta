"""M463 controlled neutral physiology between independently acquired roles.

A short zero-sensory native window is an actual physical intervention, not
a state reset. Compare same extra ticks before the first vs between the two
roles, with current frames and natural completion. Gap fixed prospectively.
"""
import torch
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from .ordered_native_role_readback import _one,may_advance

def state_counts(core):
    refr=[c.pyr.refr.detach() for c in core.moe_cortex.columns]
    total=sum(x.numel()for x in refr)
    return dict(tick=int(core.chemistry.tick),refractory=sum(int(torch.count_nonzero(x>0))for x in refr),cells=total)

def quiet(core,n):
    if type(n)is not int or not 1<=n<=4:raise ValueError('bounded physical gap')
    prior=state_counts(core);frames=[]
    # Zero external sensory cue, no target/answer, same actual native router.
    z=torch.zeros(64,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
    for _ in range(n):
        start=int(core.chemistry.tick)
        out=core._single_tick_cortical_step(z,hippocampal_learning_override=False)
        fs=out.zone_event_frames
        assert int(core.chemistry.tick)==start+1 and len(fs)==1 and fs[0].tick_id==start+1
        f=fs[0]
        frames.append(dict(tick=f.tick_id,spikes=int(f.spikes_by_zone.sum()),
                           mesh_delivered=int(torch.count_nonzero(f.mesh_final_source>=0))))
    return dict(before=prior,after=state_counts(core),frames=frames)

def readback_gap(core,prompts,*,placement,max_decisions=4,gap_ticks=2):
    if placement not in ('none','before','between') or type(max_decisions)is not int or not 1<=max_decisions<=16 or type(gap_ticks)is not int or not 1<=gap_ticks<=4:raise ValueError('fixed bounded gap policy')
    prompts=tuple(prompts)
    if len(prompts)!=2 or prompts[0]==prompts[1] or any(type(p)is not str or not p.strip()for p in prompts):raise ValueError('two independent authorized clause prompts')
    anchor=capture_native_checkpoint(core);remaining=max_decisions;rows=[];gap=None
    with core.evaluation_context():
        if placement=='before':gap=quiet(core,gap_ticks)
        for i,prompt in enumerate(prompts):
            if i==1 and placement=='between':gap=quiet(core,gap_ticks)
            out=_one(core,prompt,remaining)
            rows.append(out);remaining-=out['decision_count']
            if not may_advance(out,remaining):break
        if len(rows)==2:
            assert rows[0]['end_tick']+(gap_ticks if placement=='between' else 0)==rows[1]['start_tick']
    assert capture_native_checkpoint(core)==anchor
    return dict(placement=placement,rows=rows,gap=gap,used_decisions=max_decisions-remaining,
                physical_ticks=sum(r['physical_ticks']for r in rows)+(len(gap['frames']) if gap is not None else 0),
                rollback_exact=True,all_parts_completed=len(rows)==2 and all(r['learned_eos'] and not r['empty'] and r['eventless_decisions']==0 for r in rows))
