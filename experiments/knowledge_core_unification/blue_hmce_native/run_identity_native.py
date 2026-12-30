#!/usr/bin/env python3
"""Tagged-source research runner reusing exact native experiment engine.

Only source fixture and source geometry adapter change. Actual runtime,
observer, teacher, native free generation and rollback remain run_native.py.
"""
import argparse,json
from pathlib import Path
import run_native as engine
import identity_native_adapter as adapter
import identity_source_panel as panel

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=adapter.MODES,default=list(adapter.MODES))
    p.add_argument("--orders",nargs="+",choices=["AB","BA"],default=["AB"])
    p.add_argument("--seed",type=int,choices=[3407,3421],default=3407)
    p.add_argument("--waves",type=int,choices=[1,2,3],default=3)
    p.add_argument("--repeats",type=int,choices=[1,2],default=2)
    p.add_argument("--phase-limit",type=int,choices=[1,2],default=1)
    p.add_argument("--seconds",type=int,default=1800)
    p.add_argument("--mechanical",action="store_true")
    p.add_argument("--diagnostic-continue",action="store_true")
    a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    engine.req(not a.out.exists(),"unique output")
    engine.req(len(set(a.modes))==len(a.modes)and len(set(a.orders))==len(a.orders),"unique arms/orders")
    # Explicit dependency substitution in fresh research process, not native
    # source mutation. The generic runner uses same exact source API.
    engine.sp=panel;engine.na=adapter
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n";written+=len(l)
            engine.req(written<=700*1024**2,"evidence size");f.write(l);f.flush()
        try:engine.run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
