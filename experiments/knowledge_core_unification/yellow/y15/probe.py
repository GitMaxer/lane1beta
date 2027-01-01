"""Reuse exact completed Y08 A72 task with distinct local onset pair guard."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import margin_guard as mg
import recovery_bridge as rb
import pair_credit as pc
P=Path(__file__).resolve().parents[1]/'y08'/'probe.py'
PIN='77d3a6f1cc59673b4b9939ed4ad45585b7f9c3fc75ed85e87800298dfdf303f1'
if hashlib.sha256(P.read_bytes()).hexdigest()!=PIN:raise RuntimeError('exact completed Y08 A72 task required')
spec=importlib.util.spec_from_file_location('y08_exact_a72',P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(3083,3091),required=True);p.add_argument('--guard',choices=pc.MODES,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    with a.out.open('x')as f:
        def emit(r):
            line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';base.req(f.tell()+len(line)<=450*1024**2,'raw evidence cap');f.write(line);f.flush()
        try:
            with rb.scope()as pin,base.orig.ar.hook(mg,'Guard',pc.PairGuard):
                a.observer_pin=pin;base.run(a,emit)
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',seed=a.seed,regime=a.guard,error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
