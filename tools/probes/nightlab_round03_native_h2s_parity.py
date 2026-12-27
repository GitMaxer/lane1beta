"""Actual reduced Flat ordinary H2S pathway parity on separate pinned runs."""
import torch,json
from test_volume_h2s_nmda import _matched_core
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree

def main():
 torch.set_num_threads(2);rows=[]
 for enabled in (False,True):
  c=_matched_core(enabled,3.);g=torch.Generator().manual_seed(7403)
  for i in range(24):
   if i==12:c.chemistry.request_sleep()
   out=c.life.tick(c,torch.rand(64,generator=g),route_lock_ids=[0,1])
   rows.append(dict(enabled=enabled,i=i,state=data_sha256(c.export_runtime_state()),raw=data_sha256(export_runtime_tree(out))))
 print(json.dumps(rows,sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
