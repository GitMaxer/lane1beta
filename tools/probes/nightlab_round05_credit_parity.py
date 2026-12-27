import json, random
import numpy as np
import torch
from test_v19_spiking_language import tiny_core
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree

def main():
 torch.set_num_threads(1)
 rows=[]
 for seed in (19,73):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  c=tiny_core();loop=c.spiking_language_loop;loop.ensure_tokens(list(range(32)))
  for i in range(3):
   x=torch.full((64,),.1)+torch.eye(64)[i]*.2
   out=c.life.present(c,x,plastic_override=True,hippocampal_learning_override=False,route_lock_ids=[0,1]);
   s=loop.predict(out,loop.token_ids)
   res=loop.learn(out,target_token=i,token_ids=loop.token_ids,task_modulation=.5,modulators={'ach':.5,'da':.4})
   rows.append(dict(seed=seed,i=i,runtime=data_sha256(c.export_runtime_state()),score=data_sha256(s),result=data_sha256(res),event=loop.last_spike_nonzero,ticks=[f.tick_id for f in out.zone_event_frames],update=res.get('updated')))
 print(json.dumps(rows,sort_keys=True))
if __name__=='__main__':main()
