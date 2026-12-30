"""Actual P19 common native A144 exposure test; fixed repeated source curriculum."""
import argparse,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for v in (19,27):sys.path.insert(0,str(ROOT/f"purple_context_v{v}"))
spec=importlib.util.spec_from_file_location("p27",ROOT/"purple_context_v27/run.py");p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
p19=p27.p19
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),required=True);p.add_argument("--credit",choices=("stock","hard","dose"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.waves=6;a.eval_each=True;a.recovery=False;p19.train_wave=p27.train_wave
    old=p19.rp.native_schedule
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"fixed six waves")
        return old(es,((w-1)%3)+1)
    p19.rp.native_schedule=schedule
    try:r=p19.run(a)
    finally:p19.rp.native_schedule=old
    r["variant"]="extended_A144";a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,a.credit,"A144",flush=True)
