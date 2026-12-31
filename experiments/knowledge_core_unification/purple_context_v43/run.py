"""Actual train/read factorial, native basal cap scoped to real token windows."""
import argparse,contextlib,importlib.util,inspect,json,sys,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p42",ROOT/"purple_context_v42/run.py");p42=importlib.util.module_from_spec(spec);spec.loader.exec_module(p42)
p19=p42.p19;p27=p42.p27
def driver():
    # Keep the actual P19 driver and omit only unnecessary A1/A2/A4/A5
    # detached free panels. Actual six-wave teacher schedule is unchanged.
    source=textwrap.dedent(inspect.getsource(p19.run))
    seam="if wave==a.waves or a.eval_each:"
    p19.req(source.count(seam)==1,"one exact detached panel selection seam")
    ns=dict(vars(p19));exec(compile(source.replace(seam,"if wave in (3,a.waves):"),"<P43 exact driver with fixed A3/A6 evaluation>","exec"),ns)
    return ns["run"]
def cap_window(core,cap,learning,inv,original):
    def window(*args,**kwargs):
        p19.req(kwargs.get("cortical_learning") is learning and kwargs.get("extra_windows")==0,"one genuine matched native learning/read window")
        before=int(core.chemistry.tick)
        with p42.cap_scope(core,cap):r=original(*args,**kwargs)
        actual=int(core.chemistry.tick)-before
        p19.req(actual==4,"actual fixed four-tick window")
        inv.append(actual);return r
    return window
def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(2963,2971,3011),required=True);p.add_argument("--credit",choices=("stock","dose"),required=True);p.add_argument("--train-cap",type=int,choices=(4,20),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route="context";a.waves=6;a.eval_each=False;a.recovery=False
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;old_train=p19.train_wave
    panels={};meta={};train_receipts=[]
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"six fixed waves");return old_schedule(es,((w-1)%3)+1)
    def train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
        inv=[];original=core._present_language_window
        with p19.ar.hook(core,"_present_language_window",cap_window(core,float(a.train_cap),True,inv,original)):
            w=p27.train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets)
        p19.req(len(inv)==w["actual"]["expected_positions"]==48 and sum(inv)==192 and w["actual"]["physical_ticks"]==240,"native teacher windows and fixed budget")
        train_receipts.append(dict(wave=wave,cap_ms=a.train_cap,actual_windows=len(inv),actual_decoder_ticks=sum(inv),total_training_ticks=w["actual"]["physical_ticks"]))
        return w
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        result=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        if tag not in ("A3","A6","negative"):return result
        owner=nr.digest(core);orig=core._present_language_window;inv=[];name=tag+"_rise4"
        with p19.ar.hook(core,"_present_language_window",cap_window(core,4.,False,inv,orig)):
            q=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,name,guard,targets,0,False)
        p19.req(nr.digest(core)==owner and len(inv)==sum(len(z["ranks"])for z in q),"exact same native owner and decoder windows")
        panels[name]=q;meta[name]=dict(cap_ms=4,called=len(inv),actual_decoder_ticks=sum(inv),max_window_ticks=max(inv),no_extra_dwell=True)
        return result
    p19.rp.native_schedule=schedule;p19.assay=assay;p19.train_wave=train_wave
    try:r=driver()(a)
    finally:p19.rp.native_schedule=old_schedule;p19.assay=old_assay;p19.train_wave=old_train
    r["variant"]="native_train_read_basal_cap";r["train_cap"]=a.train_cap;r["panels"].update(panels);r["native_rise_receipts"]=meta;r["native_train_receipts"]=train_receipts
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.credit,a.train_cap,flush=True)
if __name__=="__main__":main()
