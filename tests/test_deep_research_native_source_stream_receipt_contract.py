import pytest
import torch

from tools.probes.deep_research.native_source_stream_receipt_contract import ReceiptQualifiedSourceStream

def receipt(k, events=(True,True)):
    return dict(key=k,family="family",source_record_sha256="a"*64,split="train",query_mode="phase",
                expected_ids=[1,9],positions=[dict(position=i,target=t,eventful=event) for i,(t,event) in enumerate(zip((1,9),events,strict=True))])

def keys(k):
    return ((k,0,1),(k,1,9))

def vals(n=2):
    return torch.ones(n,dtype=torch.double)

def gate():
    return ReceiptQualifiedSourceStream([receipt("a"),receipt("b")],keys("a")+keys("b"),vals(4),vals(4),eos_token=9)

@pytest.mark.parametrize("mutate",[
    lambda r:r.update(split="test"),
    lambda r:r.update(family="wrong"),
    lambda r:r.update(source_record_sha256="b"*64),
    lambda r:r.update(query_mode="foreign"),
    lambda r:r["positions"].pop(),
    lambda r:r["positions"].reverse(),
    lambda r:r["positions"][0].update(target=9),
    lambda r:r["positions"][0].update(eventful=1),
    lambda r:r.update(expected_ids=[2,9]),
    lambda r:r.update(key="foreign"),
    lambda r:r.pop("expected_ids"),
    lambda r:r.update(positions=None),
    lambda r:r["positions"][0].pop("eventful"),
    lambda r:r.update(source_record_sha256="bad"),
])
def test_malformed_receipt_does_not_advance(mutate):
    s=gate()
    r=receipt("a")
    mutate(r)
    with pytest.raises(ValueError):s.observe(r,keys("a"),vals(),vals())
    assert s.status()["observed_prompts"]==0 and s.status()["status"]=="pending"
    assert s.observe(receipt("a"),keys("a"),vals(),vals())["status"]=="pending"
    assert s.observe(receipt("b"),keys("b"),vals(),vals())["admitted"]

def test_eventless_is_valid_observed_loss_not_invalid_receipt():
    s=gate()
    q=receipt("a",(False,True))
    # A missing gap row is valid only because the receipt explicitly records a non-eventful position.
    z=s.observe(q,(("a",1,9),),vals(1),vals(1))
    assert z["status"]=="rejected" and z["witness"]["lost"][0]["reason"]=="missing_event"
    assert z["censored_prompts"]==1 and not z["complete_source_inventory"]

def test_gap_inventory_and_no_positive_admission():
    s=gate()
    with pytest.raises(ValueError):s.observe(receipt("a"),keys("a")[::-1],vals(),vals())
    with pytest.raises(ValueError):s.observe(receipt("a"),keys("a")[:1],vals(1),vals(1))
    with pytest.raises(ValueError):s.observe(receipt("a"),keys("a")+keys("b"),vals(4),vals(4))
    assert s.status()["observed_prompts"]==0
    q=receipt("a")
    with pytest.raises(ValueError):ReceiptQualifiedSourceStream([q],keys("a")[::-1],vals(),vals(),eos_token=9)
    z=ReceiptQualifiedSourceStream([q],keys("a"),-vals(),-vals(),eos_token=9)
    result=z.observe(q,keys("a"),vals(),vals())
    assert result["status"]=="rejected_no_positive_source" and result["complete_source_inventory"]
