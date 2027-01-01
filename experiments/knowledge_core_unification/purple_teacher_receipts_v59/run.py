#!/usr/bin/env python3
"""P59 native training capture; exact existing P19 stock and hook-on controls."""
import argparse,contextlib,importlib.util,json,sys
from pathlib import Path
from capture import Recorder,req
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--receipts',required=True,type=Path);p.add_argument('--initial-w',required=True,type=Path);p.add_argument('--seed',type=int,default=2963);p.add_argument('--seconds',type=int,default=1800);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.route='context';a.credit='stock';a.waves=1;a.eval_each=False;a.recovery=False
    req(not a.out.exists() and not a.out.with_suffix('.waves.jsonl').exists(),'unique result destination')
    base=a.repo/'experiments/knowledge_core_unification/purple_context_v19'
    sys.path.insert(0,str(base));sp=importlib.util.spec_from_file_location('p19',base/'run.py');p19=importlib.util.module_from_spec(sp);sp.loader.exec_module(p19)
    old_scope=p19.ar.PositionScope;old_train=p19.train_wave
    recorder=Recorder(a.receipts,a.initial_w)
    class Scope(old_scope):
        @contextlib.contextmanager
        def teacher(self,out,target,position,lesson_id,mod):
            with super().teacher(out,target,position,lesson_id,mod):
                recorder.start(self,out,target)
                yield self
        def result(self,r):
            super().result(r);recorder.finish(self,r)
    def train(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets):
        req(credit.mode=='stock','no treatment')
        old_call=credit.call
        recorder.bind(credit,nr.digest(core))
        credit.call=lambda W,x,e,gain,**kw:recorder.writer(W,x,e,gain,kw,old_call)
        p19.ar.PositionScope=Scope
        try:return old_train(core,Flat,rows,Pair,wave,writer,query,credit,emit,nr,guard,targets)
        finally:
            credit.call=old_call;p19.ar.PositionScope=old_scope
            if recorder.current is None:recorder.unbind()
    p19.train_wave=train
    try:
        r=p19.run(a)
        req(recorder.rows==sum(w['actual']['expected_positions']for w in r['waves']),'complete exact capture coverage')
        a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    finally:
        recorder.close();p19.train_wave=old_train;p19.ar.PositionScope=old_scope
if __name__=='__main__':main()
