#!/usr/bin/env python3
"""Pinned peer native experiment engine, Orange per-source decoder MAP adapter."""
import argparse,json,hashlib
from pathlib import Path
import run_native as engine
import tagged_native_map as adapter
import identity_source_panel as panel
from peer_asset_root import peer_asset_root

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--modes',nargs='+',choices=adapter.MODES,default=list(adapter.MODES));p.add_argument('--orders',nargs='+',choices=['AB','BA'],default=['AB']);p.add_argument('--seed',type=int,choices=[3407,3421,9153],default=9153);p.add_argument('--waves',type=int,choices=[1,2,3],default=3);p.add_argument('--repeats',type=int,choices=[1,2],default=2);p.add_argument('--phase-limit',type=int,choices=[1,2],default=1);p.add_argument('--seconds',type=int,default=2400);p.add_argument('--mechanical',action='store_true');p.add_argument('--diagnostic-continue',action='store_true');a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
 adapter.verify_pins();engine.req(hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()=='ab09828fdde658a031354511bfb8412e8536752d74ac384cc00cf6d7e04fd384','exact peer native engine');engine.req(len(set(a.modes))==len(a.modes)and len(set(a.orders))==len(a.orders),'unique arms/orders')
 engine.sp=panel;engine.na=adapter;written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n';written+=len(l);engine.req(written<=700*1024**2,'evidence bound');f.write(l);f.flush()
  try:
   with peer_asset_root(a.assets)as peer_root:
    a.assets=peer_root;engine.run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
