"""Actual P19 replay; detached post-native first-read capacity diagnosis."""
import argparse,contextlib,functools,importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"purple_context_v19"))
spec=importlib.util.spec_from_file_location("p19",ROOT/"purple_context_v19/run.py");p19=importlib.util.module_from_spec(spec);spec.loader.exec_module(p19)

class FirstCapture:
    def __init__(self):self.rows=[];self.original=p19.assay;self.added_panel=None
    def assay(self,core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery=0,release=False):
        if tag!="A3":
            return self.original(core,Flat,rows,writer,query,mode,nr,observe,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        p19.req(query is not None and recovery==0 and writer.fact_bank.counts()["events"]==72,"fixed actual final source-qualified owner")
        labels=sorted({targets[e.source_id][0]for e in writer.events.values()if e.split=="train"})
        p19.req(len(labels)==4,"fixed supervised lexical classes")
        @contextlib.contextmanager
        def qualified_observer(c,want,ids,cap):
            with observe(c,want,ids,cap)as(ranks,receipts):
                old=c._language_token_distribution
                def observe_read(*a,**kw):
                    pos=int(a[2]if len(a)>2 else kw["pos"]);prefix=list(a[1]if len(a)>1 else kw["prefix"])
                    z=old(*a,**kw)
                    if pos==0:
                        p19.req(not prefix and query.event is not None and len(z[0])==50257,"actual onset source")
                        event=query.event;scores=z[1];l=c.spiking_language_loop
                        x=l.decoder_input(l.last_features).detach()
                        eventful=bool(l.last_spike_nonzero)
                        if eventful:p19.req(torch.allclose(x@l.w_projector,scores,atol=2e-6,rtol=2e-6),"actual physical readout")
                        target=targets[event.source_id][0];p19.req(target in labels,"known actual case")
                        self.rows.append(dict(key=event.source_id,split=event.split,role=event.cue.role,identity=event.cue.literal,context=event.context.literal,target=target,eventful=eventful,
                            read=x.tolist(),read_sha=nr.data_sha256(x),score_sha=ranks[-1]["score_f32_sha256"],winner=int(scores.argmax()),
                            four=[float(scores[t])for t in labels],rank=int((scores>scores[target]).sum())+1,labels=labels))
                    return z
                with p19.ar.hook(c,"_language_token_distribution",functools.wraps(old)(observe_read)):
                    yield ranks,receipts
        held=self.original(core,Flat,rows,writer,query,mode,nr,qualified_observer,GenerationCase,score_raw,tag,guard,targets,recovery,release)
        train=[x for x in p19.pf.freeze(core,list(writer.events.values()),p19.rp.observed_facts())if x["split"]=="train"]
        p19.req(len(train)==24,"exact training source inventory")
        self.added_panel=self.original(core,Flat,train,writer,query,mode,nr,qualified_observer,GenerationCase,score_raw,"diagnostic-train",guard,targets,recovery,release)
        p19.req(len(self.rows)==40 and len({r["key"]for r in self.rows})==40,"actual proof of first read inventory")
        for z,r in zip(held+self.added_panel,self.rows):
            p19.req(z["key"]==r["key"] and z["ranks"][0]["feature_sha256"]==r["read_sha"] and z["ranks"][0]["score_f32_sha256"]==r["score_sha"],"independent actual read/score receipt join")
        return held
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=p19.SEEDS,required=True);p.add_argument("--route",choices=("context","fact"),required=True);p.add_argument("--credit",choices=("stock","hard","dose"),required=True);p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=int,default=1500);a=p.parse_args()
    p19.req(not a.out.exists() and not a.out.with_suffix(".waves.jsonl").exists(),"unique disposable output")
    a.assets=a.assets.resolve();a.repo=a.repo.resolve();a.waves=3;a.eval_each=False;a.recovery=False
    cap=FirstCapture();old=p19.assay;p19.assay=cap.assay
    try:r=p19.run(a)
    finally:p19.assay=old
    r.update(variant="first_read_geometry",native_train_panel=cap.added_panel,actual_first_reads=cap.rows)
    a.out.write_text(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n");print("FINISHED",a.seed,a.route,a.credit,"geometry",flush=True)
