"""Actual P19 common native relation runner, fixed context-ID comparator."""
import argparse,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
sys.path.insert(0,str(ROOT/"purple_context_v22"))
spec=importlib.util.spec_from_file_location("p19",ROOT/"purple_context_v19/run.py");p19=importlib.util.module_from_spec(spec);spec.loader.exec_module(p19)
from frame import Frame,install_frame
from phase import qualified_phase
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--kind",choices=("signed","orthogonal"),required=True);p.add_argument("--route",choices=("context","sham"),required=True);p.add_argument("--angle",type=float,choices=(.125,.65),default=.125);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="stock";frame=Frame(p19.rp.CONTEXTS,a.kind)
    with install_frame(p19.pf.rt,p19.pf.lp,p19.ar.hook,frame),qualified_phase(p19.pf.rt,p19.pf.lp,p19.ar.hook,a.angle,a.angle):
        r=p19.run(a)
    r.update(variant="fixed_"+a.kind,angle=a.angle)
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.kind,a.route,a.angle,flush=True)
