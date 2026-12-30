#!/usr/bin/env python3
"""Targeted same-name opposing tagged orientation mechanical cohort.

Does not modify the frozen generic identity runner or source inventory. The
predeclared mechanical index positions pick actual paired observations rather
than mixed question/template positions; all source IDs/raw bytes unchanged.
"""
import sys,types
import run_identity_native as engine
import identity_source_panel as original

def sources(phase):
    z=list(original.sources(phase));z[3],z[4]=z[4],z[3];z[11],z[12]=z[12],z[11]
    assert [z[i].source_id for i in (0,3,8,11)]==[f"{phase}-train-0-0-sender-0",f"{phase}-train-0-1-sender-0",f"{phase}-train-1-0-sender-0",f"{phase}-train-1-1-sender-0"]
    return tuple(z)

if __name__=="__main__":
    assert "--mechanical"in sys.argv and "--seed"in sys.argv and sys.argv[sys.argv.index("--seed")+1]=="3421","predeclared paired mechanical cohort only"
    engine.panel=types.SimpleNamespace(**{x:getattr(original,x)for x in("FACETS","teacher_inventory","negatives","schedule")},sources=sources)
    engine.main()
