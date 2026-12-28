from ziwago.research.cam_context import FactVersion,VersionLedger
from ziwago.research.cam_qualifier_lattice import qualifier_key
from ziwago.research.cam_interval_validity import interval_metadata,interval_segments

def test_forward_only_interval_half_open_and_change():
    k=qualifier_key("s","r",(("room","a"),))
    q=(("room","a"),)
    rows=(FactVersion("a",k,"x",1,0,None,"caller"),FactVersion("b",k,"y",2,10,20,"caller",("a",)))
    v=VersionLedger(rows)
    assert interval_segments(v,"s","r",q,start=0,end=30,known_at=1)==((0,30),)
    assert interval_metadata(v,"s","r",q,start=0,end=30,known_at=1)["status"]=="known"
    d=interval_metadata(v,"s","r",q,start=0,end=30,known_at=2)
    assert d["status"]=="changed" and [(r["start"],r["end"]) for r in d["segments"]]==[(0,10),(10,20),(20,30)]
    assert interval_metadata(v,"s","r",q,start=10,end=20,known_at=2)["status"]=="known"
    assert interval_metadata(v,"s","r",(),start=10,end=20,known_at=2)["status"]=="incomplete_context"

def test_large_integer_boundary_not_midpoint():
    n=2**53+1;k=qualifier_key("s","r",())
    v=VersionLedger((FactVersion("a",k,"x",1,n,n+1,"s"),FactVersion("b",k,"y",2,n+1,n+2,"s")))
    assert interval_segments(v,"s","r",(),start=n,end=n+2,known_at=2)==((n,n+1),(n+1,n+2))
    r=interval_metadata(v,"s","r",(),start=n,end=n+2,known_at=2)
    assert r["status"]=="changed" and r["segments"][0]["supporting_records"]==("a",)
