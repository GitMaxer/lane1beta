"""Experimental fixed-tick inference reference, not native Flat.

All candidate tensors are computed before commit. One aggregated device
validation per tick is intentional; trusted subkernels do not synchronize.
"""
import torch
from ring_history import RingHistory
from tensor_dynamics import receptor,availability,traces

class Engine:
    def __init__(self,mesh,diffusion,initial,chemistry=True,metabolism=True):
        if initial.ndim!=2 or initial.shape[1]!=mesh.n or initial.shape[0]<1 or diffusion.n!=mesh.n or initial.dtype not in (torch.float32,torch.float64) or mesh.dtype!=initial.dtype or diffusion.dtype!=initial.dtype or mesh.device!=initial.device or diffusion.device!=initial.device:
            raise ValueError("geometry")
        if type(chemistry) is not bool or type(metabolism) is not bool or not bool((torch.isfinite(initial)&(initial>=0)&(initial<=1)).all()):
            raise ValueError("invalid initial state")
        self.mesh=mesh
        self.diffusion=diffusion
        self.chemistry=chemistry
        self.metabolism=metabolism
        self.x=initial.detach().clone()
        self.energy=torch.ones_like(initial)
        self.field=torch.zeros_like(initial)
        self.bound=torch.zeros_like(initial)
        self.available=torch.ones_like(initial)
        self.memory=initial.new_zeros((*initial.shape,3))
        self.history=RingHistory(mesh.depth,initial)
        self.history._push_validated(self.x)
        self.now=0
        self.zero=initial.new_zeros(())
        self.tau=initial.new_tensor(20.)
        self.recovery=initial.new_tensor(.01)
        self.cost=initial.new_tensor(.02)
        self.kon=initial.new_tensor(.3)
        self.koff=initial.new_tensor(.2)
        self.desensitize=initial.new_tensor(.1)
        self.taus=initial.new_tensor([5.,50.,500.])

    @torch.no_grad()
    def tick(self,drive):
        if drive.shape!=self.x.shape or drive.dtype!=self.x.dtype or drive.device!=self.x.device:
            raise ValueError("drive geometry")
        if self.history.ticks!=self.now+1:
            raise ValueError("history clock mismatch")
        incoming=drive+self.history._deliver_validated(self.mesh)
        field=self.diffusion._step_validated(.99*self.field+.01*self.x,1)
        bound=receptor(self.bound,field,self.kon,self.koff,1)
        available=availability(self.available,bound,self.desensitize,self.recovery,1)
        if self.chemistry:
            incoming=incoming*(1+bound*available)
        energy=self.energy if self.metabolism else torch.ones_like(self.energy)
        target=energy*torch.tanh(incoming).clamp_min(0)
        x=torch.lerp(self.x,target,-torch.expm1(-1/self.tau))
        rate=self.recovery+(self.cost if self.metabolism else self.zero)*self.history._lag_view(1)
        next_energy=torch.lerp(energy,self.recovery/rate,-torch.expm1(-rate))
        memory=traces(self.memory,x,self.taus,1)
        candidates=(x,next_energy,field,bound,available,memory)
        # Reject malformed incoming/owned state even if saturation hides it.
        old=(self.x,self.energy,self.field,self.bound,self.available,self.memory)
        # Fuse field admission into one vector instead of issuing separate
        # tiny reductions for every field. The only host sync is bool(valid).
        fields=torch.cat([v.reshape(-1) for v in (*old,*candidates)])
        signals=torch.cat((drive.reshape(-1),incoming.reshape(-1),rate.reshape(-1)))
        eps=4*torch.finfo(x.dtype).eps
        valid=(torch.isfinite(signals).all()&(rate>0).all()&
               (torch.isfinite(fields)&(fields>=0)&(fields<=1+eps)).all())
        if not bool(valid):
            raise ValueError("nonfinite or unphysical tick; state not committed")
        # No writes above this line. All shapes/devices already validated.
        self.history._push_validated(x)
        self.x,self.energy,self.field,self.bound,self.available,self.memory=candidates
        self.now+=1
        return x.clone()
