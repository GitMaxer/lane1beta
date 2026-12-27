import json
import torch
from ziwago.cognition.language.sll_bulk_objective import score_full_vocab
from ziwago.cognition.language.trace_role_geometry import raw_scaled_metrics
from ziwago.organism.trainer_handoff import data_sha256
g=torch.Generator().manual_seed(971)
x=torch.rand(16,516,generator=g)
w=torch.nn.functional.normalize(torch.randn(516,50257,generator=g),dim=0)
y=torch.randint(50257,(16,),generator=g)
event=torch.arange(16)%3!=0
result={}
for chunk in (4096,8192):
 result[str(chunk)]={'score':score_full_vocab(x,w,y,chunk=chunk),
  'raw':raw_scaled_metrics(x,w,y,eventful=event,scale=8.,chunk=chunk),
  'replay':raw_scaled_metrics(x,w,y,eventful=event,scale=8.,chunk=chunk,rank_cache_bytes=0)}
print(json.dumps(dict(metrics=result,source_sha=data_sha256((x,w,y,event))),sort_keys=True))
