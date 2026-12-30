import argparse,json,collections
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import numpy as np
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from readout_width_audit import native_loop,read_archive,archived_frame,basis,cosine,req
from balanced_width import balanced_initializer
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('scale',type=Path);p.add_argument('--out',type=Path,required=True);z=p.parse_args()
torch.set_num_threads(1)
a,b=read_archive(z.base,256,native_loop(256)),read_archive(z.scale,512,native_loop(512))
req(a['start']['W']==b['start']['W']and a['start']['source_witnesses']==b['start']['source_witnesses'],'exact frozen same W/source witnesses')
eb,tb,contract=balanced_initializer();variants={}
for ename in ('nativeE','balancedE'):
 for tname in ('nativeT','baseT'):
  name=ename+'_'+tname;c=native_loop(512)
  if ename=='balancedE':c.mesh_vector_encoder=eb.clone()
  if tname=='baseT':c.temporal_encoder=tb.clone()
  variants[name]=c
metrics=collections.defaultdict(list);cases=[]
with z.scale.open()as f:
 for l in f:
  r=json.loads(l)
  if not(r['stage']=='panel'and r['tag']=='pre'):continue
  key=(r['arm'],r['key']);ar=a['rows'][key]['actual'];br=b['rows'][key]['actual'];fs=[archived_frame(x,512)[0]for x in r['events']if x['stage']=='physical'and x['position']==0 and not x['prep']];req(fs,'actual first position frames')
  u=br[:64];prior=torch.zeros_like(u);result={}
  for name,c in variants.items():
   parent=SpikingLanguageLoop.cortical_features(c,SimpleNamespace(zone_event_frames=tuple(fs)),mode='normal');binding=F.normalize((torch.cat((u,prior))@basis(c)).square(),dim=0);pop=c.last_mesh_vector_bins.mean(0)@c.temporal_encoder
   if bool(pop.norm()>1e-6):pop=F.normalize(pop,dim=0)
   v=torch.cat((br[:128],binding,pop,parent[-4:]))
   if name=='nativeE_nativeT':req(torch.equal(v,br),'actual archived native read blocks exact')
   q=dict(binding_cosine_to_base=cosine(binding,ar[128:384]),population_cosine_to_base=cosine(pop,ar[384:512]),read_cosine_to_base=cosine(v,ar),read_L2_to_base=float((v.double()-ar.double()).norm()),binding_norm=float(binding.norm()),population_norm=float(pop.norm()));metrics[name].append(q);result[name]=q
  cases.append(dict(arm=key[0],source=key[1],variants=result))
req(len(cases)==128,'complete archive')
r=dict(owner_allocated=False,cases=cases,base_raw_SHA=a['raw_sha'],scale_raw_SHA=b['raw_sha'],balanced_contract=contract,median_metrics={name:{k:float(np.median([q[k]for q in rows]))for k in rows[0]}for name,rows in metrics.items()},limits='Actual captured Mesh frames and observed u/history fixed; native parent + binding/population arithmetic. Missing afferents not reconstructed, no W, score or native acquisition claim.')
with z.out.open('x')as f:json.dump(r,f,sort_keys=True,allow_nan=False,indent=2)
print(json.dumps({k:v for k,v in r.items()if k!='cases'},sort_keys=True))
