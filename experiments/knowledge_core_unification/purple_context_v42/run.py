"""Actual paired native basal attack latency experiment; no runtime edit."""
import argparse,contextlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for v in (19,27):sys.path.insert(0,str(ROOT/f"purple_context_v{v}"))
spec=importlib.util.spec_from_file_location("p27",ROOT/"purple_context_v27/run.py");p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
p19=p27.p19
CAPS=(20.,8.,4.)
@contextlib.contextmanager
def cap_scope(core,cap):
    p19.req(cap in CAPS,"fixed native basal rise caps")
    cols=core.moe_cortex.columns
    p19.req(all(float(getattr(c.pyr,"basal_rise_cap_ms",20.))==20. for c in cols),"unmodified native baseline cap")
    with contextlib.ExitStack()as stack:
        for c in cols:stack.enter_context(p19.ar.hook(c.pyr,"basal_rise_cap_ms",cap))
        yield
    p19.req(all(float(getattr(c.pyr,"basal_rise_cap_ms",20.))==20. for c in cols),"native cap restored")
def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(2963,2971),required=True);p.add_argument("--credit",choices=("dose","stock"),default="dose");p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route="context";a.waves=6;a.eval_each=False;a.recovery=True;p19.train_wave=p27.train_wave
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;panels={};meta={}
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"six fixed waves");return old_schedule(es,((w-1)%3)+1)
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        result=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        if tag!="A6":return result
        owner=nr.digest(core);orig=core._present_language_window
        for cap in CAPS:
            inv=[]
            def language_window(*args,**kwargs):
                p19.req(kwargs.get("cortical_learning")is False and kwargs.get("extra_windows")==0,"read-only normal native window")
                before=int(core.chemistry.tick)
                with cap_scope(core,cap):r=orig(*args,**kwargs)
                inv.append(int(core.chemistry.tick)-before)
                return r
            name="rise"+str(int(cap))
            with p19.ar.hook(core,"_present_language_window",language_window):
                q=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,name,guard,targets,0,False)
            p19.req(nr.digest(core)==owner and all(0<t<=4 for t in inv) and len(inv)==sum(len(z["ranks"])for z in q),"actual fixed read window, prior owner unchanged")
            panels[name]=q;meta[name]=dict(cap_ms=cap,called=len(inv),actual_decoder_ticks=sum(inv),max_window_ticks=max(inv),no_extra_dwell=True)
        return result
    p19.rp.native_schedule=schedule;p19.assay=assay
    try:r=p19.run(a)
    finally:p19.rp.native_schedule=old_schedule;p19.assay=old_assay
    r["variant"]="native_basal_attack_cap";r["panels"].update(panels);r["native_rise_receipts"]=meta
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.credit,flush=True)
if __name__=="__main__":main()
