"""Isolated real GenesisSynapse decay law, seeded weight fixtures, no host behavior."""
from pathlib import Path
import json,copy
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.scco.replay_qualification import qualified_capture

def run():
    torch.set_num_threads(1);runs=[]
    for seed in [2711,2713,2719,2729,2731]:
        torch.manual_seed(seed)
        for sign in ['exc','inh']:
            syn=GenesisSynapse(16,12,USSynapseCfg(density=1.,sign=sign))
            polarity=1 if sign=='exc' else -1
            syn.w_slow.fill_(polarity*.3);syn.w_fast.copy_(polarity*(.05+.15*torch.rand_like(syn.w_fast)));syn.tag.fill_(1.)
            base=copy.deepcopy(syn);base.w_fast.zero_();base.tag.zero_()
            control=copy.deepcopy(syn);captured=copy.deepcopy(syn)
            before=(syn.w_slow+syn.w_fast-base.w_slow).abs().sum().item()
            st=qualified_capture(captured,torch.ones(syn.n_pre),.1)
            assert st['applied_transfer_l1']>0
            torch.testing.assert_close(captured.w_slow+captured.w_fast,syn.w_slow+syn.w_fast)
            rows=[];prev=0
            for t in (0,1000,2000,4000,8000):
                for obj in (base,control,captured):obj.advance_time(t-prev,decay_weights=True)
                prev=t
                rows.append(dict(ms=t,control=float(((control.w_slow+control.w_fast)-base.w_slow).abs().sum())/before,captured=float(((captured.w_slow+captured.w_fast)-base.w_slow).abs().sum())/before))
            runs.append(dict(seed=seed,sign=sign,rows=rows,applied_l1=st['applied_transfer_l1'],slow_decay=syn.cfg.decay))
    summary=[dict(ms=r['ms'],control=sum(x['rows'][i]['control'] for x in runs)/len(runs),captured=sum(x['rows'][i]['captured'] for x in runs)/len(runs)) for i,r in enumerate(runs[0]['rows'])]
    result=dict(runs=runs,summary=summary,note='Seeded weight fixtures, actual advance_time decay enabled. Subtract matched slow-only baseline; no behavior or learning claim. dt aggregated per interval; no spiking.')
    Path('results/retention_15.json').write_text(json.dumps(result,indent=2));print(summary)
if __name__=='__main__':run()
