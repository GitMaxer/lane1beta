"""Actual CAM XXXV physical certificate vs full scan on real event snapshots, fresh independent SHD recordings."""
import argparse,gzip,hashlib,json,random
from pathlib import Path
import numpy as np
import torch,h5py
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase35 import read
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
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
  while len(group)<4:
   progress=False
   for s in sorted(buckets,key=lambda s:(len([i for i in group if speakers[i]==s]),s)):
    if buckets[s] and len(group)<4:group.append(buckets[s].pop());progress=True
   assert progress
  selected.extend(group)
 return list(map(int,rng.permutation(selected)))
def snapshot(times,units,width):
 t=np.floor(np.asarray(times)/.01).astype(np.int64);u=np.asarray(units).astype(np.int64)
 assert t.shape==u.shape and np.all(t>=0) and np.all((u>=0)&(u<700))
 if (t>=120).any():return None,{'reason':'cropped stream'}
 counts=np.zeros((120,width),dtype=np.int64);np.add.at(counts,(t,(u*width)//700),1);assert counts.sum()==len(t)
 ks=np.flatnonzero(counts[30:].sum(1)>0)
 if not len(ks):return None,{'reason':'no event at/after bin30'}
 k=int(ks[0]+30);return np.log1p(counts[k]).astype(np.float32)/4.,{'bin':k,'source_events':int(len(t)),'selected_events':int(counts[k].sum())}
def run(seed,ss,assets,excluded):
 with h5py.File(assets/'shd_test.h5','r')as f:
  labels=f['labels'][:];speakers=f['extra/speaker'][:];ids=split(labels,speakers,excluded,ss)
  assert len(ids)==len(set(ids))==80 and not set(ids)&excluded
  emit({'stage':'inventory','seed':seed,'fixed_ids':ids,'known_first':64,'novel_last':16})
  for width in (32,128):
   rows=[]
   for pos,i in enumerate(ids):
    x,meta=snapshot(f['spikes/times'][i],f['spikes/units'][i],width)
    if x is None:emit({'stage':'source_refusal','seed':seed,'width':width,'index':i,**meta});continue
    rows.append({'index':i,'position':pos,'role':'known' if pos<64 else 'novel','x':x,**meta})
   train=[r for r in rows if r['role']=='known'];novel=[r for r in rows if r['role']=='novel']
   if len(train)<2 or not novel:emit({'stage':'owner_refusal','seed':seed,'width':width,'reason':'insufficient source snapshots'});continue
   raw=np.stack([r['x']for r in train+novel]);gain=np.random.default_rng(seed+12345+width).uniform(.9,1.1,size=width).astype(np.float32)
   drop=[3,19] if width==32 else [12,13,14,15,76,77,78,79]
   dropped=raw.copy();dropped[:,drop]=0.
   for preprocess in ('raw','mean_center'):
    transform=lambda x:x.copy() if preprocess=='raw' else (x-x.mean(axis=-1,keepdims=True,dtype=np.float64).astype(np.float32)).astype(np.float32)
    x=transform(raw)
    if not np.all(np.linalg.norm(x[:len(train)],axis=1)>0):emit({'stage':'owner_refusal','seed':seed,'width':width,'preprocess':preprocess,'reason':'zero transformed anchor'});continue
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    h=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    with sensory_write_trial(h,namespace=f'shd-certificate-{seed}-{width}-{preprocess}',count=len(train),disposable=True)as writes:
     for v in x[:len(train)]:h.step(torch.from_numpy(v),ach=.8,adenosine=0.,learn=True);h.reset_ca3_sequence()
    assert h.tick_n==h.n_stored==len(train)==len(writes)
    eids=[r['eid']for r in writes]
    emit({'stage':'owner','seed':seed,'width':width,'preprocess':preprocess,'actual_writer':writes,'actual_eids':eids,
       'known_count':len(train),'actual_rows':[{**r,'x':r['x'].tolist()}for r in train+novel],
       'transformed_anchor_vectors':x[:len(train)].tolist(),'gain':gain.tolist(),'drop':drop})
    for name,q in [('clean',raw),('gain10pct',raw*gain),('drop',dropped)]:
     q=transform(q);ok=np.flatnonzero(np.linalg.norm(q,axis=1)>0);queries=q[ok].copy()
     full=read(h,queries,SensoryPolicy('raw_scan_only',.75,.2))
     results={'full':full}
     for arm,frac in [('half',.5),('three_quarters',.75)]:
      z=read(h,queries,SensoryPolicy('certified_raw',.75,.2,projection_fraction=frac))
      for a,b in zip(full['rows'],z['rows'],strict=True):
       assert (a['chosen_eid'],a['actual_output_sha256'],a['mismatch'],a['source'])==(b['chosen_eid'],b['actual_output_sha256'],b['mismatch'],b['source'])
       assert not b['certificate']['bound_violation']
      results[arm]=z
     emit({'stage':'read','seed':seed,'width':width,'preprocess':preprocess,'view':name,'indices':ok.tolist(),'query_vectors':queries.tolist(),'arms':results})
 return set(ids)
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--deep-source',type=Path,required=True);p.add_argument('--prior',type=Path,nargs='+',required=True);a=p.parse_args()
 torch.set_num_threads(1);md5=filehash(a.assets/'shd_test.h5.gz','md5');sha=filehash(a.assets/'shd_test.h5')
 assert md5=='3062a80ec0c5719404d5b02e166543b1'and sha=='47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3'
 excluded=set()
 for f in sorted(a.deep_source.glob('reports/research/shd*/raw.json')):
  d=json.load(open(f));excluded.update(int(x['index'])for x in d.get('inventory',[])if x['split']=='test')
 for path in a.prior:
  for r in map(json.loads,gzip.open(path,'rt')):
   if r['stage']=='inventory':excluded.update(r.get('fixed_ids',r.get('sample_ids',[])))
 emit({'stage':'start','source_commit':'d5c5b7d1efab32571e7c200bf2fdb6516f836c5d','runtime_source_sha':runtime_source_sha256(),'dataset':'official SHD test CC-BY4.0','archive_md5':md5,'hdf5_sha256':sha,'prior_excluded':len(excluded),'seeds':[337,347],
       'threshold':.75,'margin':.2,'scope':'Native local sensory anchor decision only; no real speech classification or performance claim.'})
 for s,ss in ((337,20270107),(347,20270108)):excluded.update(run(s,ss,a.assets,excluded))
 emit({'stage':'summary','status':'complete'})
if __name__=='__main__':main()
