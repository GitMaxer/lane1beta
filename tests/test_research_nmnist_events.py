import pytest
import torch
from ziwago.research.nmnist_events import decode_events,event_bins

def row(x,y,p,t):
    return bytes((x,y,(p<<7)|((t>>16)&127),(t>>8)&255,t&255))

def test_sensor_overflow_and_mass():
    raw=row(0,0,0,8000)+row(0,240,0,0)+row(33,33,1,1)
    x,y,p,t,overflow=decode_events(raw)
    assert t.tolist()==[8000,8193] and overflow==1
    v,r=event_bins(raw)
    assert v.shape==(72,32) and r["events"]==2 and r["cropped"]==0
    assert torch.equal(v[1,[0,31]],torch.full((2,),torch.log(torch.tensor(2.)).item()/4))

def test_invalid_sensor_data():
    for raw in (b"",b"abc",row(34,0,0,1),row(0,0,0,2)+row(1,1,1,1)):
        with pytest.raises(ValueError):decode_events(raw)
