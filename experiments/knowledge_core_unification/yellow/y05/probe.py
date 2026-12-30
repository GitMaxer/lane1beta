#!/usr/bin/env python3
"""Y05 reuses exact Y04 factorized task with native local STOP credit control."""
import argparse,hashlib,json
from pathlib import Path
import role_native_pilot as orig
import projector_guard as pg
import importlib.util

BASE=Path(__file__).resolve().parents[1]
Y04=BASE/'y04'/'probe.py'
Y04_SHA='a1ce65e2b7313fe27525a23eff54b3ce9b6084906332622ddda292593efc158c'
GUARD_SHA='de9b3a00a0130b8a37d740c44c25a70d7e26c08a3fadf46d2c64b4dd024c1d7b'
REGIME_SEEDS=(2971,2999)

def req(ok,msg):
    if not ok:raise RuntimeError(msg)

def run(a,emit):
    req(hashlib.sha256(Y04.read_bytes()).hexdigest()==Y04_SHA and hashlib.sha256(Path(pg.__file__).read_bytes()).hexdigest()==GUARD_SHA,'exact Y04 task and projector guard')
    spec=importlib.util.spec_from_file_location('yellow_y04_fixed',Y04);y04=importlib.util.module_from_spec(spec);spec.loader.exec_module(y04)
    original_train=orig.train_wave
    from ziwago.cortex import spiking_language as sl
    actual_update=sl._update_projector
    original_scope=orig.ar.PositionScope
    guard=pg.Guard(a.guard,emit)
    def actual_train(core,Flat,rows,Pair,wave,mode,writer,query,emit,nr,limit):
        def factory(loop,mode,cap=None,eos=50256):
            scope=original_scope(loop,mode,cap,eos);guard.attach(scope,loop,actual_update);return scope
        try:
            with orig.ar.hook(orig.ar,'PositionScope',factory),orig.ar.hook(sl,'_update_projector',guard):
                return original_train(core,Flat,rows,Pair,wave,mode,writer,query,emit,nr,limit)
        finally:
            if guard.scope is not None:guard.detach()
    class Args:pass
    b=Args();b.repo=a.repo;b.assets=a.assets;b.seed=a.seed;b.mode='factorized'
    with orig.ar.hook(orig,'train_wave',actual_train):y04.run(b,emit)

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=REGIME_SEEDS,required=True);p.add_argument('--guard',choices=pg.MODES,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique evidence path')
    with a.out.open('x')as f:
        def emit(row):
            row=dict(row,projector_regime=a.guard);line=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=180*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',seed=a.seed,mode='factorized',error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
