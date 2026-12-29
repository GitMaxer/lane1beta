"""Exact Y10 native task with fixed Y15 local pair-protect credit in every arm."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import pair_credit as pc
import recovery_bridge as rb
P=Path(__file__).resolve().parents[1]/'y10'/'probe.py'
PIN='e65248ece495916595eb24589fb33cfa9de3257b9d3ba4beb663121c8133e5d6'
if hashlib.sha256(P.read_bytes()).hexdigest()!=PIN:raise RuntimeError('exact completed Y10 task required')
spec=importlib.util.spec_from_file_location('y10_exact_a72',P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def run(a,emit):
    from ziwago.cortex import spiking_language as sl
    orig=base.orig;actual_train=orig.train_wave;actual_update=sl._update_projector;actual_scope=orig.ar.PositionScope
    guard=pc.PairGuard('pair_protect',emit)
    def train(core,Flat,rows,Pair,wave,mode,writer,query,emit,nr,limit):
        def factory(loop,mode,cap=None,eos=50256):
            scope=actual_scope(loop,mode,cap,eos);guard.attach(scope,loop,actual_update);return scope
        try:
            with orig.ar.hook(orig.ar,'PositionScope',factory),orig.ar.hook(sl,'_update_projector',guard):
                return actual_train(core,Flat,rows,Pair,wave,mode,writer,query,emit,nr,limit)
        finally:guard.detach()
    with orig.ar.hook(orig,'train_wave',train):base.run(a,emit)
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(3131,3143),required=True);p.add_argument('--mode',choices=base.ct.MODES,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open('x')as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';base.req(f.tell()+len(line)<=450*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:
            with rb.scope()as pin:a.observer_pin=pin;run(a,emit)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',seed=a.seed,regime=a.mode,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
