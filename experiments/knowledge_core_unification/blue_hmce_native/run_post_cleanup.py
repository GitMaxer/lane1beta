#!/usr/bin/env python3
"""Prospective same-owner native post-CA3 single-pole comparison."""
import argparse,json,types
from pathlib import Path
import run_native as engine
import post_cleanup_adapter as adapter
import full_wave_physical as physical
import full_free_physical as freephys

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=adapter.MODES,default=list(adapter.MODES));p.add_argument("--orders",nargs="+",choices=["AB","BA"],default=["AB"])
    p.add_argument("--seed",type=int,choices=[3431,3449],default=3431)
    p.add_argument("--waves",type=int,choices=[1,2,3],default=3);p.add_argument("--repeats",type=int,choices=[1,2],default=2)
    p.add_argument("--phase-limit",type=int,choices=[1,2],default=1);p.add_argument("--seconds",type=int,default=2400)
    p.add_argument("--mechanical",action="store_true");p.add_argument("--diagnostic-continue",action="store_true");p.add_argument("--physiology",action="store_true");p.add_argument("--paired",action="store_true")
    a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    engine.req(not a.out.exists(),"unique output")
    engine.req(len(set(a.modes))==len(a.modes)and len(set(a.orders))==len(a.orders),"unique arms/orders")
    engine.na=adapter;engine.train_wave=physical.train_wave
    if a.paired:
        engine.req(a.mechanical,"paired orientation selector is mechanical only")
        import source_panel as source
        def sources(phase):
            z=list(source.sources(phase));z[3],z[4]=z[4],z[3];z[11],z[12]=z[12],z[11];z[18],z[19]=z[19],z[18];z[22],z[23]=z[23],z[22]
            engine.req([z[i].source_id for i in(0,3,8,11)]==[f"{phase}-train-0-0-sender-0",f"{phase}-train-0-1-sender-0",f"{phase}-train-1-0-sender-0",f"{phase}-train-1-1-sender-0"],"prospective paired train rows")
            engine.req([z[i].source_id for i in(16,19,20,23)]==[f"{phase}-heldout-0-0-sender-2",f"{phase}-heldout-0-1-sender-2",f"{phase}-heldout-1-0-sender-2",f"{phase}-heldout-1-1-sender-2"],"prospective paired held rows")
            return tuple(z)
        engine.sp=types.SimpleNamespace(**{x:getattr(source,x)for x in("FACETS","teacher_inventory","negatives","schedule")},sources=sources)
    if a.physiology:
        physical.PHYS_WITNESS=True;engine.panel=freephys.panel
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n";written+=len(l)
            engine.req(written<=700*1024**2,"evidence size")
            f.write(l);f.flush()
        try:engine.run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
