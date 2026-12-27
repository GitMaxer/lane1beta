"""Independent actual owner control: repeated full recovery plus all-silent route switches.
Run from checkout with PYTHONPATH=$PWD:$PWD/tests, no checkpoint or GPU.
"""
import json
import torch


def main():
    from test_night02_mesh_recovery_exposure import native_fixture, route_windows
    from ziwago.organism.trainer_handoff import data_sha256
    torch.set_num_threads(2)
    rows=[]
    for dwell in (1,2,3):
        for plastic in (False,True):
            c=native_fixture(); c.life.cfg.ticks_per_token=dwell
            out,calls,onsets,x=route_windows(c,([0,1],[0,1],[1,2]),cortical_learning=plastic)
            frames=out.zone_event_frames
            expected=sorted({cid for f in frames for cid in f.active_zone_ids})
            assert expected==[0,1,2] and len(calls)==3
            assert out.active_expert_ids==expected
            assert onsets==[True,False,False]
            assert len(frames)==dwell*3 and [f.tick_id for f in frames]==list(range(1,1+dwell*3))
            before=len(c.life.replay); c.life.record_credit(c,x,out,.3)
            assert len(c.life.replay)==before+1
            last={cid:f.zone_afferents[cid].flatten() for f in frames for cid in f.active_zone_ids}
            replay=c.life.replay[-1]['columns']
            assert [r['id'] for r in replay]==expected
            for r in replay: assert torch.equal(r['pre'],last[r['id']])
            rows.append(dict(dwell=dwell,plastic=plastic,physical_ticks=len(frames),onsets=onsets,ids=expected,pre_sha=[data_sha256(r['pre']) for r in replay]))
    silent=[]
    for dwell in (1,2):
        c=native_fixture(); c.life.cfg.ticks_per_token=dwell
        for col in c.moe_cortex.columns: col.pyr.refr.fill_(100)
        out,calls,onsets,x=route_windows(c,([0,1],[1,2]),cortical_learning=False)
        frames=out.zone_event_frames
        assert out.active_expert_ids==[0,1,2] and len(frames)==dwell*2
        assert all(f.spikes_by_zone.count_nonzero()==0 for f in frames)
        assert all(not bool((f.mesh_final_source>=0).any()) for f in frames)
        before=len(c.life.replay); c.life.record_credit(c,x,out,.3)
        silent.append(dict(dwell=dwell,physical_ticks=len(frames),onsets=onsets,ids=out.active_expert_ids,replay_delta=len(c.life.replay)-before,spike_total=sum(int(f.spikes_by_zone.count_nonzero()) for f in frames)))
    print(json.dumps({'three_windows':rows,'all_silent':silent},sort_keys=True,indent=2))


if __name__=='__main__':
    main()
