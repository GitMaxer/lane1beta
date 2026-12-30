"""Experimental native source/evidence-gated basal attack; no content lookup."""
import argparse,contextlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("p42",ROOT/"purple_context_v42/run.py");p42=importlib.util.module_from_spec(spec);spec.loader.exec_module(p42)
p19=p42.p19;p27=p42.p27
MODES=("fast","row_gate","fact_gate")
def row_authorized(core,writer,query):
    if query is None or query.lease is None or query.selected is None or query.source_scope is None or query.event is None:return False
    if writer.current_event is not query.event or writer.current_receipt is not query.receipt:return False
    d=query.selected
    if not d.authority or d.receipt is None:return False
    p=[v for old,v in query.proposals if old is d]
    return len(p)==1 and query.source_scope.validate_current(core,p[0])
def evidence(core,writer,query,mode):
    if mode=="fast":return 4,"UNCONDITIONAL"
    if not row_authorized(core,writer,query):return 20,"NO_CURRENT_ROW"
    if mode=="row_gate":return 4,"CURRENT_ROW"
    p19.req(mode=="fact_gate","explicit candidate")
    sid=query.event.source_id;status,permit=writer.qualify_fact(sid)
    if permit is None:return 20,status
    try:
        if status!="QUALIFIED"or not writer.current_fact(sid,permit):return 20,"STALE_FACT_PERMIT"
        cue=writer.cues.get(sid)
        if cue is None:return 20,"NO_CURRENT_CUE"
        # This native edge view contains evidence references, NEVER a response.
        # Only the status/row is consulted; never read trace or content token.
        v=writer.index.read(writer.ro,cue,query.lease,query.selected)
        if v.status!="OBSERVED"or v.row!=query.selected.receipt.row:return 20,"EDGE_"+v.status
        if not writer.current_fact(sid,permit):return 20,"STALE_FACT_PERMIT"
        return 4,"CURRENT_OBSERVED_QUALIFIED"
    finally:writer.fact_registry.release(permit)
def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(2963,2971),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route="context";a.credit="dose";a.waves=6;a.eval_each=False;a.recovery=False;p19.train_wave=p27.train_wave
    old_schedule=p19.rp.native_schedule;old_assay=p19.assay;panels={};receipts={}
    def schedule(es,w):
        p19.req(type(w)is int and 1<=w<=6,"six fixed waves");return old_schedule(es,((w-1)%3)+1)
    def assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        result=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        if tag not in ("A6","negative"):return result
        owner=nr.digest(core);orig=core._present_language_window;gen=core.pure_neural_generate_response
        for variant in MODES:
            calls=[]
            def generate(*args,**kwargs):
                calls.append([]);return gen(*args,**kwargs)
            def window(*args,**kwargs):
                p19.req(calls and kwargs.get("cortical_learning")is False and kwargs.get("extra_windows")==0,"actual scoped read-only native window")
                pre=int(core.chemistry.tick)
                cap,reason=evidence(core,writer,query,variant)
                with p42.cap_scope(core,float(cap)):r=orig(*args,**kwargs)
                delta=int(core.chemistry.tick)-pre;p19.req(delta==4,"actual bounded native dwell")
                calls[-1].append(dict(cap=cap,status=reason,ticks=delta))
                return r
            name=tag+"_"+variant
            with contextlib.ExitStack()as hooks:
                hooks.enter_context(p19.ar.hook(core,"pure_neural_generate_response",generate));hooks.enter_context(p19.ar.hook(core,"_present_language_window",window))
                q=old_assay(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,name,guard,targets,0,False)
            p19.req(nr.digest(core)==owner and len(calls)==len(q)and all(len(t)==len(z["ranks"])for t,z in zip(calls,q)),"source/owner restore and exact decoder receipt")
            panels[name]=q;receipts[name]=calls
        return result
    p19.rp.native_schedule=schedule;p19.assay=assay
    try:r=p19.run(a)
    finally:p19.rp.native_schedule=old_schedule;p19.assay=old_assay
    r["variant"]="native_authority_gated_attack";r["panels"].update(panels);r["gate_receipts"]=receipts
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.credit,flush=True)
if __name__=="__main__":main()
