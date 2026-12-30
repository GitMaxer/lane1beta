"""Actual P19 replay verifying exact cached credit direction on native writer."""
import argparse,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
spec=importlib.util.spec_from_file_location("p19",ROOT/"purple_context_v19/run.py");p19=importlib.util.module_from_spec(spec);spec.loader.exec_module(p19)
import credit
from cache import VerifyMemo
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),default="context");p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="hard";old=credit.direction;memo=VerifyMemo()
    try:
        credit.direction=memo
        r=p19.run(a)
    finally:credit.direction=old
    r["variant"]="exact_basis_memo";r["memo"]=memo.summary()
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,r["memo"],flush=True)
