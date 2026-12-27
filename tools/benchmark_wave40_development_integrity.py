import json,torch,hashlib
from ziwago.cortex.tiled_glia import TiledGlialControl
from ziwago.cortex.dcc import DevelopmentalReadinessController
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
g=torch.Generator().manual_seed(7948)
results=[]
for mode in ('off','phantom','on'):
    acl=TiledGlialControl(7, tile_size=8, tau_c=50., rho=.25, diffusion=.15,
                         min_plastic_fraction=.3,theta1=.2,theta2=1.,mode=mode)
    dcc=DevelopmentalReadinessController(7,window_w=3,tau_mature=[40.,60.,80.,100.,120.,160.,200.],min_plastic_fraction=.3)
    for i in range(250):
        dt=1.5+(i%7)*3.25
        # First 20 are highly ready; later oscillatory evidence, genuine sleep and reopening.
        if i%20 < 12:
            obs={k:torch.ones(7) for k in ('itpc','pred_accuracy','exc','inh')}
            obs['n_events']=torch.full((7,),20.)
        else:
            obs={k:torch.rand(7,generator=g) for k in ('itpc','pred_accuracy','exc','inh')}
            obs['n_events']=torch.rand(7,generator=g)*35
        retention_ok=i%6!=0
        r=dcc.tick(obs,dt,retention_ok)
        z=torch.rand(7,8,generator=g)*2
        gate=acl.step(z,dt,awake=i%9!=0,iota=(i%3)*.025,readiness=r,retention_ok=retention_ok)
        if i%19==0:
            acl.reopen([i%7,(i+2)%7]);dcc.reopen([i%7,(i+2)%7],reason='test')
        results.append((mode,i,data_sha256({'a':acl.export_state_dict(),'d':dcc.export_state_dict(),'gate':gate,'readiness':r})))
print(json.dumps(results))
