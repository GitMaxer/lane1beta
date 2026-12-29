"""Native mixed cap exposure: each source balanced 3+3 over six waves."""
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
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(2971,3011),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="stock";a.route="context";a.waves=6;a.eval_each=False;a.recovery=False
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;old_train=p19.train_wave
    panels={};meta={};train_receipts=[]
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"six fixed waves");return old_schedule(es,((w-1)%3)+1)
    def train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
        inv=[];original=core._present_language_window
        ids=sorted(x["key"]for x in rows);p19.req(len(ids)==len(set(ids))==24,"fixed source inventory")
        caps={k:(4 if (i+wave)%2==0 else 20)for i,k in enumerate(ids)}
        actual=[]
        def window(*args,**kwargs):
            i=len(inv)//2;p19.req(i<len(rows),"one cap assignment per actual lesson")
            k=rows[i]["key"];cap=caps[k]
            result=cap_window(core,float(cap),True,inv,original)(*args,**kwargs)
            actual.append((k,cap));return result
        with p19.ar.hook(core,"_present_language_window",window):
            w=p27.train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets)
        p19.req(len(inv)==w["actual"]["expected_positions"]==48 and sum(inv)==192 and w["actual"]["physical_ticks"]==240,"native teacher windows and fixed budget")
        p19.req(actual==[(x["key"],caps[x["key"]])for x in rows for _ in range(2)] and sum(cap==4 for _,cap in actual)==24,"equal content/EOS timing and fixed half-dose")
        train_receipts.append(dict(wave=wave,actual_windows=len(inv),actual_decoder_ticks=sum(inv),total_training_ticks=w["actual"]["physical_ticks"],source_caps=[(k,caps[k])for k in ids]))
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
    r["variant"]="native_mixed_basal_cap";r["train_cap"]="mixed_20_4";r["panels"].update(panels);r["native_rise_receipts"]=meta;r["native_train_receipts"]=train_receipts
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.credit,"mixed",flush=True)
if __name__=="__main__":main()
