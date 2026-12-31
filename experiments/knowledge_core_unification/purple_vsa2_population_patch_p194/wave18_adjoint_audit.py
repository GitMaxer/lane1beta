"""Independent FP64 autograd of native coincidence math on existing test frames."""
import json,sys
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import test_scalable_credit as t
from ziwago.cognition.language.scalable_events import local_credit
from ziwago.cognition.language.role_product import fit_product,_product
from ziwago.cognition.language.partner_trace import scene_read

outrows=[]
for ticks in (3,7):
 for onset in (False,True):
  for code in (None,"role-product","scene-continuity"):
   loop=t._loop(4)
   if code:
    loop.select_onset_code(code)
    loop.role_basis=fit_product(torch.randn(8,2,64,generator=torch.Generator().manual_seed(606)))
   if code=="scene-continuity":
    loop.partner_trace.copy_(F.normalize(torch.linspace(-.4,.9,128),dim=0))
    loop.partner_gate=torch.linspace(-.03,.03,129,dtype=torch.float64);loop.partner_gate[-1]=.5
   gen=torch.Generator().manual_seed(91);frames=t._frames(ticks);previous=torch.linspace(-.8,1.1,64)
   out=SimpleNamespace(zone_event_frames=frames,language_onset=onset)
   credit=torch.randn(loop.d_features,generator=gen)*.03
   loop.last_features[64:128].copy_(previous);loop.predict(out,[])
   latent,rate,direct,binding=local_credit(loop,frames,previous,onset,credit)
   E,T=loop.mesh_vector_encoder,loop.temporal_encoder
   dv=loop._temporal_bin_credit_to_ticks(latent@T.T,ticks)
   rate_ticks=loop._temporal_bin_credit_to_ticks(rate[:,None]*loop.last_mesh_population_bins.sign()*loop.rate_feature_scale/128,ticks)
   dE=binding+loop.last_mesh_population_ticks.T@dv;dT=loop.last_mesh_vector_bins.T@latent;dA=direct+dv@E.T+rate_ticks
   a=torch.cat([f.mesh_activity for f in frames]).double().requires_grad_();e=E.double().detach().requires_grad_();tem=T.double().detach().requires_grad_()
   src=torch.cat([f.mesh_final_source for f in frames]);ff=torch.stack([f.zone_afferents[:,0]for f in frames]).double();idx=src.clamp_min(0)
   mass=a.new_zeros(ticks,2).scatter_add(1,idx,a*(src>=0))
   def pool(x):return F.adaptive_avg_pool1d(x.T[None],4)[0].T
   u=F.normalize(pool((ff*mass[:,:,None]).flatten(1)).reshape(4,2,64).sum((0,1)),dim=0)
   prior=torch.zeros_like(u) if onset else previous.double()
   history=F.normalize(u+prior.roll(1),dim=0)
   basis=e.reshape(-1,128,loop.mesh_vector_dim).sum(0)
   binding=F.normalize((torch.cat((u,prior))@basis).square(),dim=0)
   pop=pool(a@e).mean(0)@tem
   if code and onset:pop=_product(u,loop.role_basis)
   rate=pool(a).abs().mean(1)*loop.rate_feature_scale
   features=torch.cat((u,history,binding,pop,rate))
   if code=="scene-continuity":
    extra=features.new_zeros(256)if onset else scene_read(features,loop.partner_trace.double(),loop.partner_gate)
    features=torch.cat((features,extra))
   pn=features[384:512]; pp=pn/pn.norm() if pn.norm()>1e-6 else pn
   features=torch.cat((features[:384],pp,features[512:]))
   objective=features@credit.double()
   grads=tuple(torch.zeros_like(x) if g is None else g for x,g in zip((e,tem,a),torch.autograd.grad(objective,(e,tem,a),allow_unused=True)))
   metrics={}
   for tag,calc,ref in zip(("E","T","A"),(dE,dT,dA),grads,strict=True):
    metrics[tag]={"relative":float((calc.double()-ref).norm()/max(float(ref.norm()),1e-12)),"maxabs":float((calc.double()-ref).abs().max())}
   maxfeature=float((features.detach()-loop.last_features.double()).abs().max())
   outrows.append(dict(ticks=ticks,onset=onset,code=code,errors=metrics,feature_max_abs=maxfeature))
print(json.dumps(outrows,indent=2))
assert max(e['relative']for row in outrows for e in row['errors'].values())<3e-5
