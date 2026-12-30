#!/usr/bin/env python3
"""Prospective bidirectional native continual learning (frozen source atlas).

Strict A/B acquisition eligibility remains independent of diagnostic
continuation. Actual prior learned specific source answers are followed into
second-phase retention even on a failed strict gate. No production switch.
"""
import argparse,json
from pathlib import Path
import run_native as engine
import continual_adapter as adapter
import full_wave_physical as physical
import apical_native_overlay as apical

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[3481,3491],required=True)
    p.add_argument('--orders',nargs='+',choices=['AB','BA'],default=['AB','BA'])
    p.add_argument('--modes',nargs='+',choices=adapter.MODES,required=True)
    p.add_argument('--waves',type=int,choices=[1,2,3],default=3);p.add_argument('--repeats',type=int,choices=[1,2],default=2)
    p.add_argument('--seconds',type=int,default=8000);p.add_argument('--apical',action='store_true')
    a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.phase_limit=2;a.mechanical=False;a.diagnostic_continue=True
    engine.req(not a.out.exists()and len(set(a.modes))==len(a.modes)and 'stock'in a.modes and len(set(a.orders))==len(a.orders),'unique prospective comparison with stock')
    # Full actual training tick observer (no chemistry arrays by default to
    # preserve resource budget); all exact native physical frame/writer joins.
    engine.na=adapter;engine.train_wave=physical.train_wave
    if a.apical:engine.panel=apical.panel;engine.train_wave=apical.train_wave
    written=0
    with a.out.open('x')as f:
        def emit(r):
            nonlocal written
            l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n';written+=len(l)
            engine.req(written<=1400*1024**2,'bounded continual evidence storage');f.write(l);f.flush()
        try:engine.run(a,emit)
        except BaseException as e:
            emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
