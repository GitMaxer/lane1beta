"""Corrupt/legacy replay records cannot be consumed before admission."""
import pytest
import torch

from test_scco_integration import reduced
from ziwago.organism.trainer_handoff import data_sha256


@pytest.mark.parametrize('bad',['cue_width','cue_nan','duplicate_zone','pre_width','priority_nan'])
def test_invalid_selected_replay_preserved_for_exact_recovery(bad):
    c=reduced(3739);l=c.life
    cue=torch.ones(64);out=l.tick(c,cue);l.record_credit(c,cue,out,1.)
    item=l.replay[0]
    if bad=='cue_width':item['cue']=torch.ones(63)
    elif bad=='cue_nan':item['cue'][0]=float('nan')
    elif bad=='duplicate_zone':item['columns'].append(dict(item['columns'][0]))
    elif bad=='pre_width':item['columns'][0]['pre']=item['columns'][0]['pre'][:-1].clone()
    elif bad=='priority_nan':item['priority']=float('nan')
    c.chemistry.request_sleep();l.last_replay_ms=-1000.
    before_queue=data_sha256(l.replay);before_last=l.last_replay_ms
    with pytest.raises(ValueError,match='replay'):
        l.tick(c,torch.zeros(64))
    # Chemistry may have advanced to NREM already; fail-stop is deliberate.
    assert l.torn_tick_report is not None
    assert data_sha256(l.replay)==before_queue and l.last_replay_ms==before_last
    assert l.replay_events==0


def test_atomic_tick_retains_invalid_queue_exactly_without_claiming_repair():
    c=reduced(3741);l=c.life
    cue=torch.ones(64);out=l.tick(c,cue);l.record_credit(c,cue,out,1.)
    l.replay[0]['cue']=torch.ones(63); c.chemistry.request_sleep();l.last_replay_ms=-1000.
    before=data_sha256(l.export_tick_snapshot(c))
    with pytest.raises(ValueError,match='replay'):
        l.atomic_tick(c,torch.zeros(64))
    assert l.torn_tick_report is None
    assert data_sha256(l.export_tick_snapshot(c))==before
