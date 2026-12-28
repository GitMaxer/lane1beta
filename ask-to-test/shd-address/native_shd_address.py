"""Public SHD test split, actual native temporal EC/DG/CA3/context addresses.
Fixed disjoint sample panels, native DHT store+query. No label fitness/classifier.
"""
import argparse,hashlib,json,random
from pathlib import Path
import numpy as np
import torch,h5py
from tools.probes.deep_research_v_shd_native_memory import event_bins,split_indices,BINS,DIM,MD5,HDF5_SHA256
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
def sha_file(path,kind):
 h=hashlib.new(kind)
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
 return h.hexdigest()
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
def as_tensor(x):return x.detach().cpu().contiguous().clone()
def receipt(x):return {'sha':data_sha256(x),'shape':list(x.shape),'values':x.tolist()}
@torch.no_grad()
def run(path,source,seed,split_seed,excluded):
 cfg=HippocampusCfg(n_ec=DIM,n_dg=96,n_ca3=64)
 owner=DualHippocampus(cfg,input_dim=DIM,seed=seed);h=owner.episodic
 owner.laplace.reset_state();snapshot=export_runtime_tree(owner);base=data_sha256(snapshot)
 def restore():
  load_runtime_tree(owner,snapshot,_reuse_current_tensors=True,_remove_missing_attributes=True)
  assert data_sha256(export_runtime_tree(owner))==base
 def capture(stream):
  restore();chosen=None
  for k,x in enumerate(stream):
   b=owner.tick_n;sub=h.tick_n
   out=owner.tick(x,ach=.7,adenosine=.1,learn=False,token_event=bool(x.norm()))
   assert owner.tick_n==b+1 and h.tick_n==sub+1
   if chosen is None and k>=30 and bool(x.count_nonzero()):
    candidate=torch.relu(h.dg_to_ca3_sparse(out.hippo.dg))*(.5+.5*.7)
    if h._has_informative_ca3_pattern(candidate):
     chosen={'bin':k,'ec':as_tensor(out.hippo.ec),'dg':as_tensor(out.hippo.dg),'ca3':as_tensor(out.hippo.ca3),
       'raw_ca3':as_tensor(candidate),'context':as_tensor(h._context_ema)}
     chosen['raw_bipolar']=as_tensor(h._binarize(chosen['raw_ca3']))
     chosen['completed_bipolar']=as_tensor(h._binarize(chosen['ca3']))
     chosen['slots']=h.modality_codes(chosen['ec'],chosen['dg'],chosen['ca3'],context=chosen['context'])
  return chosen
 def serialize(x):
  return {k:(receipt(v)if isinstance(v,torch.Tensor)else v) for k,v in x.items()}
 chosen_rows=[];shifted=[];ticks=0;events_presented=0
 with h5py.File(path/'shd_test.h5','r')as f:
  labels=f['labels'][:];speakers=f['extra/speaker'][:]
  ids=split_indices(labels,speakers,set(map(int,speakers)),4,split_seed,excluded)
  ids=list(map(int,np.random.default_rng(split_seed+1).permutation(ids)))
  assert len(ids)==80 and len(set(ids))==80 and not set(ids)&excluded
  emit({'stage':'inventory','seed':seed,'split_seed':split_seed,'test_split':'official','sample_ids':ids,'source_excluded_count':len(excluded),'initial_owner_sha':base,'shards':h.vsa_dht.n_shards,'n_ec':cfg.n_ec,'n_dg':cfg.n_dg,'n_ca3':cfg.n_ca3,
        'store_first':64,'unstored_last':16,'shift_first':16,'source_source_sha':runtime_source_sha256()})
  for position,idx in enumerate(ids):
   stream,total,cropped=event_bins(f['spikes/times'][idx],f['spikes/units'][idx])
   desc={'index':idx,'position':position,'role':'store' if position<64 else 'unstored','label':int(labels[idx]),'speaker':int(speakers[idx]),'events':total,'cropped':cropped,'input_sha':data_sha256(stream)}
   if cropped:
    emit({'stage':'capture_refusal','seed':seed,**desc,'reason':'cropped input'});continue
   obs=capture(stream);ticks+=BINS;events_presented+=total
   if obs is None:
    emit({'stage':'capture_refusal','seed':seed,**desc,'reason':'no eligible raw CA3 event'});continue
   chosen_rows.append((desc,obs))
   emit({'stage':'capture','seed':seed,**desc,'observation':serialize(obs)})
   if position<16:
    if bool(stream[-1].count_nonzero()):
     emit({'stage':'shift_refusal','seed':seed,**desc,'reason':'last bin nonzero, no mass-losing onset shift'});continue
    delayed=torch.cat([torch.zeros_like(stream[:1]),stream[:-1]],dim=0)
    assert torch.equal(delayed[1:],stream[:-1]) and torch.equal(delayed[0],torch.zeros_like(delayed[0]))
    assert torch.equal(delayed.double().sum(0),stream.double().sum(0))
    fp32_reduction_diff=float((delayed.sum(0)-stream.sum(0)).abs().max())
    d=capture(delayed);ticks+=BINS;events_presented+=total
    if d is None:emit({'stage':'shift_refusal','seed':seed,**desc,'reason':'no eligible shifted raw CA3 event'});continue
    shifted.append((desc,d));emit({'stage':'shift_capture','seed':seed,**desc,'shift_input_sha':data_sha256(delayed),'exact_FP64_encoding_sum':True,'FP32_encoding_reduction_max_abs':fp32_reduction_diff,'observation':serialize(d)})
 restore();dht=h.vsa_dht;stored={}
 assert len(h.episodes)==0 and len(dht.episodes_vsa)==0
 for desc,x in chosen_rows:
  if desc['role']!='store':continue
  eid=dht.next_ep_id
  stored_ok=h.store_episode(x['ec'],x['dg'],x['ca3'],1.,.1,context=x['context'])
  assert stored_ok and dht.next_ep_id==eid+1 and dht.episode_slot_codes[eid]==tuple(x['slots'])
  stored[desc['index']]=eid
  emit({'stage':'native_store','seed':seed,'index':desc['index'],'dht_id':eid,'actual_slot_codes':dht.episode_slot_codes[eid],'actual_equal_to_captured':True,'resident_count':len(h.episodes)})
 pre=data_sha256(export_runtime_tree(owner))
 for kind,cases in (('clean',chosen_rows),('onset_shift',shifted)):
  for desc,x in cases:
   q=x['slots'];ret=dht.retrieve_multiprobe(q,ca1_mismatch=.25,top_k=5)
   # Independently tabulate all exact quantized-code candidates; this isn't native top-k ranking.
   exact=[eid for eid,v in dht.episode_slot_codes.items()if tuple(v)==tuple(q)]
   ca3_shard_exact=[eid for eid,v in dht.episode_slot_codes.items()if v[2]==q[2]]
   emit({'stage':'native_query','seed':seed,'kind':kind,'index':desc['index'],'target_dht_id':stored.get(desc['index']),
        'exact_full_slot_matches':exact,'exact_CA3_shard_matches':ca3_shard_exact,'result':ret})
 assert data_sha256(export_runtime_tree(owner))==pre
 emit({'stage':'seed_summary','seed':seed,'actual_native_local_ticks':ticks,'presented_original_event_mass':events_presented,
       'actual_native_stores':len(stored),'actual_native_queries':len(chosen_rows)+len(shifted),'bank_unchanged_during_queries':True})
 return set(ids)
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);md5=sha_file(a.assets/'shd_test.h5.gz','md5');sha=sha_file(a.assets/'shd_test.h5','sha256')
 assert md5==MD5['test'] and sha==HDF5_SHA256['test']
 ex=set();prior=[]
 for file in sorted(a.source.glob('reports/research/shd*/raw.json')):
  d=json.load(open(file));ids={int(r['index'])for r in d.get('inventory',[])if r['split']=='test'}
  if not ids:continue
  assert d['asset_hashes']['test']['hdf5_sha256']==sha
  prior.append({'report':file.parent.name,'prior_test_count':len(ids),'sha256':sha_file(file,'sha256')});ex.update(ids)
 emit({'stage':'start','source_commit':'b67c28c2d8b5f728e0f3a58199be11a8ea6c7c6f','dataset':'SHD official public test CC-BY 4.0','archive_md5':md5,'hdf5_sha256':sha,
  'prior_inventories':prior,'excluded_unique_test_ids':len(ex),'seeds':[1201,1213],'split_seeds':[20270101,20270102]})
 for seed,ss in ((1201,20270101),(1213,20270102)):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  ex.update(run(a.assets,a.source,seed,ss,ex))
 emit({'stage':'summary','status':'completed','scope':'native local DualHippocampus event streams and exact observed DHT addresses, not classification, language or false recognition safety'})
if __name__=='__main__':main()
