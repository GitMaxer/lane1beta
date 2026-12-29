"""Actual P19 common native A72; gated Mesh-vector encoder writer after A1."""
import argparse,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for v in (19,27):sys.path.insert(0,str(ROOT/f"purple_context_v{v}"))
spec=importlib.util.spec_from_file_location("p27",ROOT/"purple_context_v27/run.py");p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
p19=p27.p19
from bound import BoundScope
def select_scope(loop,credit,wave,policy):
    s=BoundScope(loop,credit)
    if wave>1:s.mode=policy
    return s
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),required=True);p.add_argument("--policy",choices=("freeze","content_only"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="stock"
    def wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
        old=p27.BoundScope
        p27.BoundScope=lambda l,c:select_scope(l,c,wave,a.policy)
        try:return p27.train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets)
        finally:p27.BoundScope=old
    p19.train_wave=wave
    r=p19.run(a);r["variant"]="encoder_"+a.policy
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,a.policy,flush=True)
