"""Actual P19 common native A72 with hardened P27 joint+closure policy."""
import argparse,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for v in (19,23,26,27):sys.path.insert(0,str(ROOT/f"purple_context_v{v}"))
spec=importlib.util.spec_from_file_location("p27",ROOT/"purple_context_v27/run.py");p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
from combine import JointMature,HardMature
p19=p27.p19
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),required=True);p.add_argument("--variant",choices=("joint","hard"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="hard";p19.NativeCredit=JointMature if a.variant=="joint"else HardMature;p19.train_wave=p27.train_wave
    r=p19.run(a);r["variant"]=a.variant+"_mature"
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,a.variant,flush=True)
