"""Controlled conflicting net weight intervention, not functional task learning."""
import copy,json
from pathlib import Path
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.scco.episodic_responsibility import EpisodeLedger,fast_snapshot


def run():
    rows=[]
    for sign,p in [('exc',1),('inh',-1)]:
        for a in [.125,.15625,.1875,.21875,.25]:
            s=GenesisSynapse(2,2,USSynapseCfg(density=1.,sign=sign))
            s.w_slow.fill_(p*.25);s.w_fast.zero_();s.tag.fill_(1.)
            l=EpisodeLedger();cue=torch.ones(2)
            for e in range(2):
                b=fast_snapshot([s]);s.w_fast[0,0]+=p*a;l.record(e,e,1.,b,[s])
            for mode in ('none','old','new'):
                c=copy.deepcopy(s);ll=copy.deepcopy(l)
                tr=0. if mode=='none' else ll.capture(0 if mode=='old' else 1,[c],[cue],.5)['slow_l1']
                b=fast_snapshot([c]);c.w_fast[0,0]-=p*a
                ll.record(2,2,1.,b,[c])
                old_slow=tr if mode=='old' else 0.
                rows.append(dict(sign=sign,initial_share=a,mode=mode,transfer=tr,old_fast=ll.mass(0),old_slow=old_slow,old_fraction=(old_slow+ll.mass(0))/a))
    summary={m:sum(r['old_fraction'] for r in rows if r['mode']==m)/10 for m in ('none','old','new')}
    result=dict(runs=rows,summary=summary,note='Two known equal signed net increments on one physical contact. Remove half the original fast reservoir by an imposed opposing change; no supervised learning, no behavior. Old retained share is measured under ledger allocation convention, not a causal decomposition.')
    Path('results/protection_16.json').write_text(json.dumps(result,indent=2));print(summary)
if __name__=='__main__':run()
