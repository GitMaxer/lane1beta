"""Prospective paired raw vs per-observation common-mode centering, fresh public event IDs.
Frozen source selection thresholds; transform only the actual observed sensor channels before native write/read.
"""
import argparse,gzip,hashlib,json,random
from pathlib import Path
import numpy as np
import torch,h5py
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase33 import query_owner,anchor_identity
PREPROCESS=None
def emit(x):print(json.dumps({**x,"preprocess":PREPROCESS},allow_nan=False),flush=True)
def transform(x):
 if PREPROCESS=="raw":return x.copy()
 if PREPROCESS=="mean_center":return (x-x.mean(axis=-1,keepdims=True,dtype=np.float64).astype(np.float32)).astype(np.float32)
 raise ValueError(PREPROCESS)
def filehash(f,algo='sha256'):
 h=hashlib.new(algo)
 with f.open('rb') as r:
  for b in iter(lambda:r.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def split(labels,speakers,excluded,seed):
 rng=np.random.default_rng(seed);selected=[]
 for label in range(20):
  buckets={int(s):[int(i)for i in rng.permutation(np.flatnonzero((labels==label)&(speakers==s)))if int(i)not in excluded]for s in sorted(set(speakers))}
  group=[]
  while len(group)<2:
   progress=False
   for s in sorted(buckets,key=lambda s:(len([i for i in group if speakers[i]==s]),s)):
    if buckets[s] and len(group)<2:group.append(buckets[s].pop());progress=True
   assert progress
  selected.extend(group)
 return list(map(int,rng.permutation(selected)))
def event_snapshot(times,units):
 t=np.floor(np.asarray(times)/.01).astype(np.int64);u=np.asarray(units).astype(np.int64)
 assert t.shape==u.shape and np.all(t>=0) and np.all((u>=0)&(u<700))
 keep=t<120
 if not keep.all():return None,{'reason':'cropped stream','cropped':int((~keep).sum())}
 counts=np.zeros((120,32),dtype=np.int64);np.add.at(counts,(t,(u*32)//700),1);assert counts.sum()==len(t)
 ks=np.flatnonzero(counts[30:].sum(1)>0)
 if not len(ks):return None,{'reason':'no event at/after bin30'}
 k=int(ks[0]+30);x=np.log1p(counts[k]).astype(np.float32)/4.
 return x,{'bin':k,'source_events':int(len(t)),'chosen_bin_events':int(counts[k].sum()),'input_sha':data_sha256(torch.from_numpy(x))}
def run(seed,ss,assets,excluded):
 with h5py.File(assets/'shd_test.h5','r')as f:
  labels=f['labels'][:];speakers=f['extra/speaker'][:];ids=split(labels,speakers,excluded,ss)
  assert len(ids)==len(set(ids))==40 and not set(ids)&excluded
  emit({'stage':'inventory','seed':seed,'split_seed':ss,'fixed_ids':ids,'first_32_store_last_8_novel':True})
  records=[]
  for pos,i in enumerate(ids):
   x,meta=event_snapshot(f['spikes/times'][i],f['spikes/units'][i])
   if x is None:
    emit({'stage':'source_refusal','seed':seed,'index':i,**meta});continue
   records.append({'index':i,'position':pos,'role':'store' if pos<32 else 'novel','label':int(labels[i]),'speaker':int(speakers[i]),'x':x,**meta})
   emit({'stage':'actual_event_snapshot','seed':seed,**{k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in records[-1].items()}})
 train=[r for r in records if r['role']=='store'];novel=[r for r in records if r['role']=='novel']
 if not train or not novel:
  emit({'stage':'owner_refusal','seed':seed,'reason':'insufficient actual source event bins'});return set(ids)
 h=Hippocampus(HippocampusCfg(n_ec=32,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
 try:
  with sensory_write_trial(h,namespace=f'shd-centered-{seed}-{PREPROCESS}',count=len(train),disposable=True)as writes:
   for row in train:
    h.step(torch.from_numpy(transform(row['x'])),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    emit({'stage':'native_write','seed':seed,'index':row['index'],'actual_writer':writes[-1]})
 except RuntimeError as err:
  emit({'stage':'owner_refusal','seed':seed,'reason':str(err),'actual_partial_native_steps':h.tick_n,'actual_stores':len(h.episodes)});return set(ids)
 assert h.tick_n==h.n_stored==len(train)==len(h.episodes)==len(writes)
 bank=np.stack([(h._binarize(row[2])>0).numpy()for row in h.episodes]);eids=[row['eid']for row in writes]
 inputs=train+novel;clean=np.stack([r['x']for r in inputs])
 # Truly observed input, fixed perturbations, no outcome tuning.
 rng=np.random.default_rng(seed+12345);gain=rng.uniform(.9,1.1,size=32).astype(np.float32)
 gain_view=clean*gain
 dropped=clean.copy();dropped[:,[3,19]]=0.
 policies={'native':SensoryPolicy('native'),'centered':SensoryPolicy('centered'),
           'raw':SensoryPolicy('raw_scan',.75,.20),'grid':SensoryPolicy('grid_scan',.95,.20),'dht_raw':SensoryPolicy('dht_raw',.80,.20)}
 emit({'stage':'owner_bank','seed':seed,'input_ids':[r['index']for r in inputs],'known_count':len(train),'actual_eids':eids,'bank':bank.astype(int).tolist(),
       'native_owner_identity':anchor_identity(h),'unique_input_hashes':len({r['input_sha']for r in train}),'unique_CA3_bytes':len({x.tobytes()for x in bank}),'gain_vector':gain.tolist(),'deleted_channels':[3,19]})
 for view,raw_q in (('clean',clean),('gain10pct',gain_view),('drop2',dropped)):
  q=transform(raw_q)
  ok=[i for i,x in enumerate(q)if np.linalg.norm(x)>0]
  for mode,policy in policies.items():
   r=query_owner(h,q[ok].astype(np.float32),policy)
   assert len(r)==len(ok)
   emit({'stage':'native_reads','seed':seed,'view':view,'mode':mode,'policy':{'threshold':policy.threshold,'margin':policy.margin},
     'indices':ok,'input_hashes':[data_sha256(torch.from_numpy(q[i].copy()))for i in ok],
     'refused_zero_input':[i for i in range(len(inputs))if i not in ok], 'actual_read_steps':len(r),'receipts':r})
 emit({'stage':'seed_summary','seed':seed,'actual_native_writes':len(train),'actual_novel_inputs':len(novel),'no_mutated_read_bank':True})
 return set(ids)
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--deep-source',type=Path,required=True);p.add_argument('--own-shd-receipt',type=Path,required=True);p.add_argument('--prior-transfer',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);md5=filehash(a.assets/'shd_test.h5.gz','md5');sha=filehash(a.assets/'shd_test.h5')
 assert md5=='3062a80ec0c5719404d5b02e166543b1'and sha=='47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3'
 excluded=set()
 for f in sorted(a.deep_source.glob('reports/research/shd*/raw.json')):
  d=json.load(open(f));r={int(x['index'])for x in d.get('inventory',[])if x['split']=='test'};excluded.update(r)
 for r in map(json.loads,gzip.open(a.own_shd_receipt,'rt')):
  if r['stage']=='inventory':excluded.update(r['sample_ids'])
 for r in map(json.loads,gzip.open(a.prior_transfer,'rt')):
  if r['stage']=='inventory':excluded.update(r['fixed_ids'])
 emit({'stage':'start','source_commit':'4074e6aa1be8555ad4063cf92dd4b57cf06b1ee1','runtime_source_sha':runtime_source_sha256(),'dataset':'official SHD test CC-BY4.0','archive_md5':md5,'hdf5_sha256':sha,'excluded_test_ids':len(excluded),'seeds':[317,331],
       'scope':'One actual observed 10ms public event bin per sample, standalone native Hippocampus sensory writer/read; not full audio stream or language.'})
 global PREPROCESS
 for s,ss in ((317,20270105),(331,20270106)):
  panels=[]
  for PREPROCESS in ('raw','mean_center'):
   random.seed(s);np.random.seed(s);torch.manual_seed(s)
   panels.append(run(s,ss,a.assets,excluded))
  assert panels[0]==panels[1];excluded.update(panels[0])
 PREPROCESS=None
 emit({'stage':'summary','status':'completed'})
if __name__=='__main__':main()
