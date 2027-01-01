"""Isolated paired CPU local pool benchmark, no host/physical ticks."""
import json,time,statistics
import numpy as np,torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.local_rng import configure_noise_stream
from experiments.knowledge_core_unification.yellow.y387.local import clone_pool
from experiments.knowledge_core_unification.yellow.y434.calibration import predict
from experiments.knowledge_core_unification.yellow.y541.observer import observed_stock
from experiments.knowledge_core_unification.yellow.y541.test_observer import eq_output,eq_pool

def run():
 torch.set_num_threads(1);out=[]
 for seed in (17411,17413,17417):
  torch.manual_seed(seed);p=USNeuronPool(128,USNeuronCfg(stochastic=True));p.reset_state(1);configure_noise_stream(p,seed,'y541');p.enable_elif_metabolic_gate=bool(seed%2)
  p.v_s+=torch.linspace(-2,20,128);p.refr[0,::3]=2;p.energy[0,::5]=.45
  a=torch.ones(1,128)*.2+torch.linspace(.8,0,128);z=torch.zeros_like(a);I=torch.full_like(a,1.5);args=(a,z,z,I);kw=dict(ach=.1,ne=.2)
  old=[];new=[]
  for i in range(80):
   q=clone_pool(p);rng=torch.random.get_rng_state();ts={}
   def baseline():
    torch.random.set_rng_state(rng);t=time.perf_counter_ns();expected=predict(p,args,kw);o=p.step(*args,**kw);ts['old']=time.perf_counter_ns()-t;return o,expected,torch.random.get_rng_state()
   def observer():
    torch.random.set_rng_state(rng);t=time.perf_counter_ns();r,actual,reason=observed_stock(q,q.step,args,kw);ts['new']=time.perf_counter_ns()-t;assert reason is None;return r,actual,torch.random.get_rng_state()
   if i%2:o,expected,post=baseline();r,actual,postb=observer()
   else:r,actual,postb=observer();o,expected,post=baseline()
   assert torch.equal(post,postb) and all(np.array_equal(x,y) for x,y in zip(actual,expected,strict=True))
   eq_output(o,r);eq_pool(p,q)
   if i>=8:old.append(ts['old']);new.append(ts['new'])
  out.append(dict(seed=seed,pairs=len(old),old_median_ns=statistics.median(old),new_median_ns=statistics.median(new),speedup=statistics.median(old)/statistics.median(new)))
 return dict(scope='isolated actual local pool operations; alternating paired order; exact output/state/RNG/diagnostics; zero native host ticks',rows=out)
if __name__=='__main__':print(json.dumps(run(),indent=2))
