"""Small actual-clock binding control, not a cortical identity decoder.
The event identity is obtained at sensory input; the tick receipt is native.
"""
import argparse,json,random
from pathlib import Path
from collections import Counter
import numpy as np,torch
from .semantic import make,data_for,event_feature,EVENTS,UNKNOWN
from .temporal import Identity
from .geometry import unit
from .efficacy import owner_pin
from ..vsa2_stage11 import composition as co
from ..vsa2_stage7.physical import clock,readonly
from ..vsa2_stage8.event_credit import scope as capture
from ..vsa2_stage8.physical import serial
from ..vsa2_stage3.native_input import ROOT
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

class ClockLedger:
    def __init__(self,start):self.last=start;self.by={};self.unresolved=0
    def receive(self,tick,identities):
        if type(tick) is not int or tick!=self.last+1:raise ValueError('native clock out of sequence')
        self.last=tick
        for j in identities:
            if j is None:self.unresolved+=1
            else:self.by.setdefault(j,[]).append(tick)
    def relation(self,a,b):
        x=self.by.get(a,[]);y=self.by.get(b,[])
        if self.unresolved or a==b or len(x)!=1 or len(y)!=1:return None
        return 1+int(np.sign(x[0]-y[0]))

def run(seed,fp):
    c=make(seed)
    try:
        data=data_for(c);owner,mem,_,_=co.acquire(data,seed);hpin=owner.digest()
        alltext=[t for ts in EVENTS for t in ts]+list(UNKNOWN)
        features={t:event_feature(c,t) for t in alltext}
        inputs={t:c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy() for t in alltext}
        models={}
        for i,k in ((2,'hybrid_stock'),(3,'hybrid_hmt')):
            fit=[(j,features[t][i]) for j,ts in enumerate(EVENTS) for t in ts[:3]]
            cal=[(j,features[t][i]) for j,ts in enumerate(EVENTS) for t in ts[3:5]]+[(None,features[t][i]) for t in UNKNOWN[:3]]
            models[k]=(i,Identity(fit,cal))
        readonly(c);base=c.export_runtime_state();pin=owner_pin(c);start=clock(c);rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        def reset():
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            assert owner_pin(c)==pin and clock(c)==start
        total=0;counts={k:Counter() for k in models}
        for n,(a,b) in enumerate(((0,1),(2,3),(4,5))):
            ta=EVENTS[a][5+n%3];tb=EVENTS[b][5+(n+1)%3]
            for arm,frames,y in (('forward',((ta,),(tb,)),0),('reverse',((tb,),(ta,)),2),('coarrival',((ta,tb),),1),('missing',((ta,),),None),('duplicate',((ta,),(ta,),(tb,)),None),('unresolved_interference',((ta,),(UNKNOWN[3],),(tb,)),None)):
                reset();ledgers={k:ClockLedger(start[0]) for k in models};receipts=[]
                with capture(c,'stock') as es:
                    for frame in frames:
                        x=np.mean([inputs[t] for t in frame],axis=0)
                        c._single_tick_cortical_step(torch.as_tensor(x,dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
                        tick=es[-1]['tick'];assert clock(c)==(tick,tick)
                        rs={k:[m.read(features[t][i]) for t in frame] for k,(i,m) in models.items()}
                        for k,ids in rs.items():ledgers[k].receive(tick,ids)
                        receipts.append(dict(tick=tick,identities=rs))
                assert len(es)==len(frames) and clock(c)==tuple(t+len(frames) for t in start);total+=len(es)
                result={}
                for k,ledger in ledgers.items():
                    j=ledger.relation(a,b);f=co.retrieve(mem,'time',co.field(0,j)) if j is not None else None
                    if f is None:j=None
                    status='correct' if y is not None and j==y else 'wrong' if y is not None and j is not None else 'refused' if y is not None else 'unknown_admit' if j is not None else 'unknown_refused'
                    counts[k][status]+=1;counts[k][arm+'_'+status]+=1;result[k]=dict(status=status,returned=j)
                fp.write(json.dumps(dict(seed=seed,track='arrival_clock',arm=arm,group=n,receipts=receipts,result=result,events=es),default=serial,allow_nan=False)+'\n');fp.flush()
        reset();assert owner.digest()==hpin
        out=dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_observations=len(data)+len(features),additional_stimulus_observations=len(inputs),actual_ticks=total,trials=18,known_pairs=9,invalid_pairs=9,arms={k:dict(v) for k,v in counts.items()},rollback_exact=True,owner_unchanged=True)
        print(seed,'actual clock arrival',out,flush=True);return out
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
