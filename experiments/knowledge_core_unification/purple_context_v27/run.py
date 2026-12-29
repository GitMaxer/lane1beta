"""P19 native exact replay with private one-use teacher projector binding."""
import argparse,contextlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
spec=importlib.util.spec_from_file_location("p19",ROOT/"purple_context_v19/run.py");p19=importlib.util.module_from_spec(spec);spec.loader.exec_module(p19)
from bound import BoundScope

def train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
    scope=BoundScope(core.spiking_language_loop,credit)
    traces=[];rec=[];credit_start=len(credit.records);start=int(core.chemistry.tick)
    def observed(r):
        r=p19.compact(r,targets)
        if r.get("stage")=="relation_native_trace":traces.append(r)
        rec.append(r)
    query.emit=observed;credit.begin_wave(scope)
    with contextlib.ExitStack()as stack:
        stack.enter_context(writer.batch_scope(core,[x["key"]for x in rows],observed))
        stack.enter_context(query.scope(training=True))
        stack.enter_context(p19.orig.a2917.observe_training(core,Flat,"primary3",rows,wave,observed,nr,guard))
        # PositionScope owns a private cloned native _learn_token and exact
        # authenticated callback. No global module projector hook.
        result=p19.ar.train(core,Pair,rows,wave,scope,observed,guard)
    p19.req(result["physical_ticks"]==10*len(rows)==int(core.chemistry.tick)-start,"actual fixed native full-window train clock")
    p19.req(len(traces)==len(rows) and len(credit.records)-credit_start==result["scored"],"exact native trace and actual native projector receipts")
    for z,x in zip(traces,rows):
        p19.req(z["source"]==x["key"] and z["actual_training_target_ids"]==targets[x["key"]],"true actual captured trace teacher")
    committed=credit.finish_wave(traces)
    row=dict(wave=wave,actual=result,traces=traces,credit=credit.records[credit_start:],bank=committed,records=rec,source_rows=len(writer.rows),fact_counts=writer.fact_bank.counts())
    emit(row)
    print("wave",wave,"scored",result["scored"],"rows",len(writer.rows),"facts",writer.fact_bank.counts(),"credit",committed,flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);p.add_argument("--waves",type=int,choices=(1,2,3),default=3);p.add_argument("--eval-each",action="store_true");p.add_argument("--recovery",action="store_true");a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.credit="hard";p19.train_wave=train_wave
    r=p19.run(a);r["variant"]="hardened_private_scope";a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,"hardened",flush=True)
if __name__=="__main__":main()
