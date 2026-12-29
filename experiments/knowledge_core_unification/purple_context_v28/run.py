"""Actual common native P19 driver with hardened P27 contrastive teacher-credit."""
import argparse,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"));sys.path.insert(0,str(ROOT/"purple_context_v27"))
spec=importlib.util.spec_from_file_location("p27",ROOT/"purple_context_v27/run.py");p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
from contrast import ContrastCredit,ShamCredit
p19=p27.p19
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),required=True);p.add_argument("--arm",choices=("true","sham"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="stock";p19.NativeCredit=ContrastCredit if a.arm=="true"else ShamCredit;p19.train_wave=p27.train_wave
    r=p19.run(a);r["variant"]="peer_"+a.arm
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,a.arm,flush=True)
