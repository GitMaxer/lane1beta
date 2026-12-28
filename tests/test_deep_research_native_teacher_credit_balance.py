"""Pure receipt contract; actual source teacher credit experiment is external probe."""
from copy import deepcopy
import pytest
from tools.probes.deep_research.native_teacher_credit_balance import summarize_teacher_credit

def receipt(i,t,p,status,loss,event):return dict(target_position=i,target_token_id=t,prefix_ids=p,
          cue_source="mesh_presented_input",loss_status=status,loss=loss,mesh_event_available=event)

def report():
    return dict(pair_training_statuses=[dict(token_credit_receipts=[
        receipt(0,3,[],"eventless",None,False),
        receipt(1,4,[3],"scored",.8,True),receipt(2,31,[3,4],"scored",.4,True)])],
        spiking_token_updates=2,spiking_recovery_extra_windows=1,spiking_recovered_tokens=1)

def test_content_and_eos_split():
    r=summarize_teacher_credit(report(),(3,4,31),31,declared_windows=1)
    assert r["content"]==dict(positions=2,eventful=1,scored=1,eventless=1,not_updated=0,loss_sum=.8)
    assert r["eos"]["scored"]==1 and r["actual_recovered_tokens"]==1 and not r["release_permitted"]

def test_stale_loss_wrong_target_wrong_count_refused():
    for k,v in [("loss",.2),("mesh_event_available",True),("target_position",2),("prefix_ids",[4])]:
        r=report();r["pair_training_statuses"][0]["token_credit_receipts"][0][k]=v
        with pytest.raises(ValueError):summarize_teacher_credit(r,(3,4,31),31,declared_windows=1)
    r=report();r["spiking_token_updates"]=1
    with pytest.raises(ValueError):summarize_teacher_credit(r,(3,4,31),31,declared_windows=1)
    with pytest.raises(ValueError):summarize_teacher_credit(report(),(3,4,31),31,declared_windows=0)
