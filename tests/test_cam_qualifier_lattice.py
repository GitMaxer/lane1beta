import pytest
from ziwago.research.cam_context import FactVersion,VersionLedger
from ziwago.research.cam_qualifier_lattice import qualifier_key,key_qualifiers,qualifier_decision

def test_explicit_causal_scope_and_supersession():
    A=(("room","alpha"),);B=(("room","beta"),);A2=A+(("load","high"),)
    key=lambda q:qualifier_key("sensor","mode",q)
    rows=(
        FactVersion("a",key(A),"on",1,0,None,"source"),
        FactVersion("b",key(B),"off",2,0,None,"source"),
        FactVersion("a2",key(A2),"off",3,10,20,"source"),
        FactVersion("a3",key(A),"off",4,15,None,"source",("a",)))
    ledger=VersionLedger(rows)
    def d(q,v,k):return qualifier_decision(ledger,"sensor","mode",q,valid_at=v,known_at=k)
    assert d((),0,0)["status"]=="unknown"
    assert d((),0,2)["status"]=="incomplete_context"
    assert d(A,15,2)["status"]=="known"
    assert d(A,15,3)["status"]=="incomplete_context"
    assert d(A2,15,3)["status"]=="conflict"
    assert d(A2,15,4)["status"]=="known"
    assert d(A,25,4)["status"]=="known"
    assert d(B,15,4)["supporting_records"]==("b",)
    with pytest.raises(ValueError):ledger.append(FactVersion("bad",key(A),"on",5,0,None,"source",("b",)))

def test_canonical_qualifiers_and_unknown():
    key=qualifier_key("a","r",(("z","x"),("a",";☀")))
    assert key_qualifiers(key)==(("a",";☀"),("z","x"))
    with pytest.raises(ValueError):qualifier_key("a","r",(("x","1"),("x","2")))
    a=FactVersion("a",key,None,1,0,None,"source")
    q=qualifier_decision(VersionLedger((a,)),"a","r",key_qualifiers(key),valid_at=0,known_at=1)
    assert q["status"]=="unknown" and q["supporting_records"]==("a",)
