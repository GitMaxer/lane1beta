"""Disposable actual Flat session, native tick/owner rollback and raw evidence."""
import json,random
import numpy as np,torch
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage8.physical import param,install,pin,delta,counts,serial
from ..vsa2_stage8.event_credit import scope as capture,commit as native_commit
from ..vsa2_stage12.efficacy import owner_pin
from ..vsa2_stage12 import physical_readout as pr

class Session:
    def __init__(self,c,seed,fp):
        self.c=c;self.seed=seed;self.fp=fp;readonly(c)
        self.base=c.export_runtime_state();self.p0=param(c)
        self.w0=c.moe_cortex.synaptic_mesh.recurrent_connection_weights.detach().clone()
        self.start=clock(c);self.digest=owner_pin(c);self.rt=torch.random.get_rng_state();self.rn=np.random.get_state();self.rr=random.getstate();self.ticks=0
    def reset(self,w=None,p=None):
        c=self.c;w=self.w0 if w is None else w;p=self.p0 if p is None else p
        c.load_runtime_state(self.base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(self.rt);np.random.set_state(self.rn);random.setstate(self.rr)
        assert owner_pin(c)==self.digest and clock(c)==self.start
        c.moe_cortex.synaptic_mesh.recurrent_connection_weights.copy_(w);install(c,p)
        assert pin(param(c))==pin(p)
    def trial(self,stimuli,arm,group,*,p=None,w=None,train=False,scope=None):
        from contextlib import nullcontext
        p=self.p0 if p is None else p;w=self.w0 if w is None else w;self.reset(w,p)
        with (nullcontext(None) if scope is None else scope) as mesh:
            with capture(self.c,'stock',authorize_commit=train) as es:
                for x in stimuli:self.c._single_tick_cortical_step(torch.as_tensor(x,dtype=self.c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
        assert len(es)==len(stimuli) and clock(self.c)==tuple(t+len(es) for t in self.start)
        assert pin(param(self.c))==pin(p) and torch.equal(self.c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w)
        proposals=native_commit(self.c,es) if train else []
        pn=param(self.c);r=dict(ticks=len(es),native_calls=len(proposals),native_nonzero=sum(v['native_update']>0 for v in proposals),native_delta=delta(p,pn),counts=counts(es))
        self.fp.write(json.dumps(dict(seed=self.seed,track='native',arm=arm,group=group,summary=r,events=es,mesh=mesh,proposals=proposals),default=serial,allow_nan=False)+'\n');self.fp.flush();self.ticks+=len(es)
        return pr.features(es),es,pn,r,mesh
    def end(self):
        self.reset();assert owner_pin(self.c)==self.digest
