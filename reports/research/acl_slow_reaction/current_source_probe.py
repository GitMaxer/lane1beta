import json,torch,math
from ziwago.cortex.tiled_glia import TiledGlialControl
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def digest(a):return data_sha256(a.export_state_dict())

def ordinary():
 out=[]
 for mode in ('on','phantom','off'):
  for n in (2,4,7):
   a=TiledGlialControl(n,3,mode=mode)
   for i in range(32):
    s=torch.linspace(0,2,n*3).reshape(n,3)*((i%5)/4)
    r=torch.linspace(0,1,n);dt=(.5,1.,2.)[i%3]
    g=a.step(s,dt,awake=i%4!=3,iota=(i%3-1)*.025,readiness=r,retention_ok=i%6!=0)
    out.append((mode,n,i,data_sha256(g),digest(a)))
 return out

def slow():
 rows=[]
 for tau in (2500.,1e8,1e9,1e10):
  a=TiledGlialControl(4,3,tau_c=tau,diffusion=.1)
  s=torch.ones(4,3); target=float(a.reaction_target(s.mean(dim=1))[0]); before=digest(a)
  for i in range(32):a.step(s,1.)
  expected=target*(-math.expm1(-32/tau))
  rows.append(dict(tau=tau,target=target,observed_C=a.C.tolist(),expected_C=expected,observed_G=a.G.tolist(),age=a.age.tolist(),before=before,after=digest(a)))
 return rows
print(json.dumps(dict(source=runtime_source_sha256(),torch=torch.__version__,ordinary=ordinary(),slow=slow()),indent=2))
