"""Disposable native owner, exact donor path, only local EventBinding/Session subclass."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
import cohort,native,owner,launch,experiment339
from relative_binding import RelativeBinding
from native import hook,require
ORIGINAL=experiment339.Session
SEED=6203
class Session94(ORIGINAL):
    def begin(self,core,prefix,pos,call):
        result,rec=super().begin(core,prefix,pos,call)
        self.binding.observe_actual(self.loop.last_features,rec['event'])
        rec['relative_receipt']=dict(self.binding.record)
        return result,rec
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--mode',choices=('contrast','relative','sham'),required=True);p.add_argument('--flip',type=int,choices=(0,1),required=True);p.add_argument('--expected-initial');a=p.parse_args()
    cohort.FIRST[SEED]=0;cohort.CONTRAST[SEED]=0;cohort.FRESH[SEED]=0
    experiment339.emit('p94_setup',seed=SEED,mode=a.mode,flip=a.flip,torch=str(torch.__version__),numpy=np.__version__,runtime_scope='local new initialized owner; exact source modules, not historical torch2.8')
    with owner.fresh(a.assets.resolve(),SEED) as (core,ids,labels,axes):
        initial=native.digest(core);require(a.expected_initial is None or initial==a.expected_initial,'exact full new initialized owner mismatch')
        with hook(experiment339,'EventBinding',RelativeBinding), hook(experiment339,'Session',Session94):
            launch.run(core,ids,labels,axes,SEED,a.mode,a.flip,initial)
        experiment339.emit('p94_done',mode=a.mode,flip=a.flip,initial=initial,owner_after=native.digest(core))
if __name__=='__main__':main()
