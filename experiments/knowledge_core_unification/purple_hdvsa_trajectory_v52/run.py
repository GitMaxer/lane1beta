"""P52 trained trajectory: matched two additional train-time physical ticks, stock evaluation."""
import argparse,contextlib,importlib.util,json,sys
from pathlib import Path
from trajectory import training_trajectory,MODES
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v27"))
spec=importlib.util.spec_from_file_location('p27',ROOT/'purple_context_v27/run.py');p27=importlib.util.module_from_spec(spec);spec.loader.exec_module(p27)
p19=p27.p19

def train_wave(mode,ledgers):
 def train(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
    if wave<=3:return p27.train_wave(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets)
    scope=p27.BoundScope(core.spiking_language_loop,credit)
    traces=[];rec=[];prep=[];credit_start=len(credit.records);start=int(core.chemistry.tick)
    def observed(r):
        r=p19.compact(r,targets)
        if r.get("stage")=="relation_native_trace":traces.append(r)
        rec.append(r)
    query.emit=observed;credit.begin_wave(scope)
    with contextlib.ExitStack()as stack:
        stack.enter_context(writer.batch_scope(core,[x["key"]for x in rows],observed))
        stack.enter_context(query.scope(training=True))
        stack.enter_context(p19.orig.a2917.observe_training(core,Flat,"primary3",rows,wave,observed,nr,guard))
        stack.enter_context(training_trajectory(core,writer,query,mode,prep))
        result=p19.ar.train(core,Pair,rows,wave,scope,observed,guard)
    p19.req(result["physical_ticks"]==12*len(rows)==int(core.chemistry.tick)-start,"matched actual teacher clock")
    p19.req(len(prep)==len(rows) and len(traces)==len(rows) and len(credit.records)-credit_start==result["scored"],"exact native teacher and trajectory receipts")
    for p,z,x in zip(prep,traces,rows):
        p19.req(p["source"]==z["source"]==x["key"] and z["actual_training_target_ids"]==targets[x["key"]],"true actual captured trace teacher")
    committed=credit.finish_wave(traces)
    row=dict(wave=wave,actual=result,traces=traces,credit=credit.records[credit_start:],bank=committed,records=rec,source_rows=len(writer.rows),fact_counts=writer.fact_bank.counts(),trajectory=prep)
    emit(row);ledgers.append(prep)
    print("wave",wave,"scored",result["scored"],"authorized",sum(x["authorized"]for x in prep),flush=True)
    return row
 return train

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(2963,2971,3011),required=True);p.add_argument('--credit',choices=('dose','stock'),required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=int,default=1500);a=p.parse_args()
 p19.req(not a.out.exists() and not a.out.with_suffix('.waves.jsonl').exists(),'unique disposable output')
 a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.route='context';a.waves=6;a.eval_each=True;a.recovery=False
 old_schedule=p19.rp.native_schedule;old_train=p19.train_wave;ledgers=[]
 def schedule(es,w):return old_schedule(es,((w-1)%3)+1)
 p19.rp.native_schedule=schedule;p19.train_wave=train_wave(a.mode,ledgers)
 try:r=p19.run(a)
 finally:p19.rp.native_schedule=old_schedule;p19.train_wave=old_train
 r['variant']='train_only_source_trajectory';r['mode']=a.mode;r['trajectory']=ledgers
 a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main()
