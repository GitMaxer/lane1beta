"""Actual C01-pin detached smoke: Ultimate + Orange inputs, no repository writes.
Uses source snapshots already verified by C01, not bundled/production.
"""
import importlib.util,sys
from pathlib import Path
from goa_api import *
from adapters import *
root=Path(__file__).resolve().parent.parent/'joint_c01'
sys.path.insert(0,str(root))
import joint_c01 as c01

def main():
    count=c01.source_check()
    w=c01.core.Map({"a":"A","b":"A","c":"A"},(c01.core.Role("choice","A","A",True),),(c01.core.Fact("f","ctx","a","choice","b","root"),))
    s=from_ultimate(w,"detached")
    r=Request(s.owner,s.version,"ctx","case",Task.LOOKUP,subject="a",target="b",roles=("choice",))
    o=dispatch(s,r);assert o.status=="positive" and verify_positive_witness(s,r,o)
    w2=w.revise(add=(c01.core.Fact("conf","ctx","a","choice","c","root2"),))
    s2=from_ultimate(w2,"detached");assert dispatch(s2,r).status=="refused"
    assert dispatch(s2,replace(r,version=s2.version)).status=="map_conflict"
    # Actual Orange live qualification on C01 fixture, no synthetic mocked ranks.
    g=c01.geometry_world(27353);result=c01.orange_rank(g).results[0]
    crosswalk=dict(zip(g["held"],g["candidate_ids"],strict=True))
    mapping=tuple((anchor,crosswalk[anchor]) for anchor in g["sets"][0]);ids=tuple(v for _,v in mapping)
    ordered=tuple(c.identity for c in result.candidates)
    # This fixture declares coordinate identities separately, not production authority.
    sr=Snapshot("detached",tuple((v,"A")for v in ids),(),(),revision="c01-geometric-fixture")
    qr=Request(sr.owner,sr.version,"scope","case",Task.RANK,candidates=ids)
    chart=from_orange(result,qr,current_binding=qr.binding(),expected_anchor_identity=mapping,chart_id="c01-g32")
    q=dispatch(sr,qr,chart=chart);assert q.status=="candidate_only" and q.values==ordered
    assert dispatch(sr,replace(qr,case_id="wrong"),chart=chart).status=="refused"
    # Actual Yellow scoped complete read is delegated, never fed geometry shortlist.
    logical,_,_,_,query,laws,*_=c01.make_logical(g,0)
    full,_,_=c01.closure_read(logical,query,laws,cap=c01.FULL,repeats=1)
    low,_,_=c01.closure_read(logical,query,laws,cap=c01.LOW,repeats=1)
    assert full["complete"] and len(full["values"])==3 and not low["complete"]
    print(f"pinned_source_blobs={count}; ultimate positive/conflict/revision PASS; Orange candidate rows={len(ids)} scope refusal PASS; Yellow complete endpoints={len(full['values'])}, low-cap unresolved PASS")

if __name__=="__main__":main()
