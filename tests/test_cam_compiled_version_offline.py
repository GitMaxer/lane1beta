"""Lossless bitemporal metadata interval and acquisition mask equivalence."""
import random
import pytest

from tools.probes.cam_research.cam_context import FactKey,FactVersion,VersionLedger
from tools.probes.cam_research.cam_compiled_version import CompiledVersionLedger

def test_exact_compiled_bitemporal_across_boundaries_and_conflicts():
    rng=random.Random(7);keys=[FactKey(f"e{i}","r","context") for i in range(4)]
    ledger=VersionLedger();prior={k:[] for k in keys}
    clk=2**53+17
    for i in range(96):
        k=keys[i%4];old=prior[k];sup=tuple(rng.sample(old,min(len(old),rng.randrange(3))))
        start=rng.randrange(-5,25);end=None if rng.randrange(3)==0 else start+rng.randrange(1,11)
        rid=f"r{i}"
        ledger=ledger.append(FactVersion(rid,k,rng.choice([None,"a","b","a"]),clk+i//2,start,end,"source",sup))
        old.append(rid)
    compiled=CompiledVersionLedger(ledger)
    for k in keys+[FactKey("missing","r","context")]:
        for v in range(-6,37):
            for t in (clk-1,clk,clk+1,clk+5,clk+14,clk+30,clk+48,clk+99):
                assert compiled.query(k,valid_at=v,known_at=t)==ledger.query(k,valid_at=v,known_at=t)
    for value in (True,float("nan"),float("inf")):
        with pytest.raises(ValueError):compiled.query(keys[0],valid_at=value,known_at=clk)
