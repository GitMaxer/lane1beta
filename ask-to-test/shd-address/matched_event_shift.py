"""Revisit the exact same event bin after +10ms onset shift, using actual source observed vectors.
Separates selection-clock change from temporal-state change; no fitted labels.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch,h5py
from tools.probes.deep_research_v_shd_native_memory import event_bins,BINS,DIM
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
def tensor(row):
 t=torch.tensor(row['values'],dtype=torch.float32).reshape(row['shape'])
 assert data_sha256(t)==row['sha']
 return t
def rec(t):return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.tolist()}
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);data=[json.loads(l)for l in open(a.reference)]
 assert data[-1]['status']=='completed'
 emit({'stage':'start','source_commit':'b67c28c2d8b5f728e0f3a58199be11a8ea6c7c6f','runtime_source_sha':runtime_source_sha256(),'source_test_sha':data[0]['hdf5_sha256'],'fixed_shift_bins':1,'scope':'Same original selected relative event k+1, no clock-selection retuning'})
 for seed in (1201,1213):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64)
  o=DualHippocampus(cfg,input_dim=DIM,seed=seed);h=o.episodic;o.laplace.reset_state()
  snap=export_runtime_tree(o);base=data_sha256(snap)
  old=[r for r in data if r.get('seed')==seed]
  inv=next(r for r in old if r['stage']=='inventory');assert base==inv['initial_owner_sha']
  captures={r['index']:r for r in old if r['stage']=='capture'}
  orig_stores=[r for r in old if r['stage']=='native_store']
  shift=[r for r in old if r['stage']=='shift_capture']
  def restore():
   load_runtime_tree(o,snap,_reuse_current_tensors=True,_remove_missing_attributes=True)
   assert data_sha256(export_runtime_tree(o))==base
  rows=[]
  with h5py.File(a.assets/'shd_test.h5','r')as f:
   for s in shift:
    idx=s['index'];oldr=captures[idx];target=oldr['observation']['bin']+1
    stream,n,crop=event_bins(f['spikes/times'][idx],f['spikes/units'][idx])
    assert not crop and n==oldr['events'] and data_sha256(stream)==oldr['input_sha'] and not bool(stream[-1].count_nonzero())
    delayed=torch.cat([torch.zeros_like(stream[:1]),stream[:-1]],dim=0)
    assert data_sha256(delayed)==s['shift_input_sha'] and torch.equal(delayed[target],stream[target-1]) and bool(delayed[target].count_nonzero())
    restore();out=None
    for k,x in enumerate(delayed):
     b=o.tick_n;sub=h.tick_n
     r=o.tick(x,ach=.7,adenosine=.1,learn=False,token_event=bool(x.norm()))
     assert o.tick_n==b+1 and h.tick_n==sub+1
     if k==target:
      raw=torch.relu(h.dg_to_ca3_sparse(r.hippo.dg))*(.5+.5*.7)
      out={'bin':k,'raw_ca3':raw.clone(),'ec':r.hippo.ec.clone(),'dg':r.hippo.dg.clone(),'ca3':r.hippo.ca3.clone(),'context':h._context_ema.clone(),'informative_raw':h._has_informative_ca3_pattern(raw)}
      out['slots']=h.modality_codes(out['ec'],out['dg'],out['ca3'],context=out['context'])
    assert out is not None
    rows.append((idx,out))
    emit({'stage':'matched_capture','seed':seed,'index':idx,'source_bin':target-1,'shift_bin':target,'actual_input_sha':data_sha256(delayed),'actual_input_event_equal':True,
          'observation':{k:rec(v)if isinstance(v,torch.Tensor)else v for k,v in out.items()}})
  restore();dht=h.vsa_dht;stored={}
  for r in orig_stores:
   idx=r['index'];x=captures[idx]['observation'];eid=dht.next_ep_id;assert eid==r['dht_id']
   assert h.store_episode(*[tensor(x[k])for k in ('ec','dg','ca3')],1.,.1,context=tensor(x['context']))
   assert tuple(tuple(v)for v in r['actual_slot_codes'])==dht.episode_slot_codes[eid]
   stored[idx]=eid
  pre=data_sha256(export_runtime_tree(o))
  for idx,x in rows:
   q=x['slots'];ret=dht.retrieve_multiprobe(q,ca1_mismatch=.25,top_k=5)
   orig=captures[idx]['observation']['slots']
   same=[list(a)==list(b)for a,b in zip(orig,q)]
   emit({'stage':'matched_query','seed':seed,'index':idx,'target':stored[idx],'same_original_slots_by_modality':same,
         'actual_CA3_raw_equal':data_sha256(x['raw_ca3'])==captures[idx]['observation']['raw_ca3']['sha'],
         'actual_context_equal':data_sha256(x['context'])==captures[idx]['observation']['context']['sha'],
         'result':ret})
  assert data_sha256(export_runtime_tree(o))==pre
  emit({'stage':'seed_summary','seed':seed,'actual_native_local_ticks':len(rows)*BINS,'reconstructed_native_stores':len(stored),'actual_native_queries':len(rows),'bank_exact_unchanged':True})
 emit({'stage':'summary','status':'completed'})
if __name__=='__main__':main()
