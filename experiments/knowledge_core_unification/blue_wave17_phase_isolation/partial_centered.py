"""Wave18H4: energy-constrained adaptive common mode attenuation.

Full deletion may suppress native representation credit despite stronger
detached contrast. Use symmetric I-lambda uu^T with FIT-only common-mode
energy fraction and a fixed 70% retention floor. No target, role answer or
HELD selection. The same operator is used on actual read and transpose credit.
"""
import contextlib,weakref,math
from functools import wraps
import numpy as np
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from .projection import typed_mask,scoped as phase_scope
from .learned import require

def attenuation(full_deletion_fit_energy,*,floor=.70):
    require(type(full_deletion_fit_energy)in(float,int) and math.isfinite(full_deletion_fit_energy)and 0<=full_deletion_fit_energy<=1,'physical FIT remaining energy')
    require(type(floor)in(float,int)and .5<=floor<1,'fixed energy floor')
    rho=1-float(full_deletion_fit_energy)
    if rho<=1-floor:return 1.
    return float(1-math.sqrt(1-(1-floor)/rho))

def apply(x,u,a):
    x=np.asarray(x,float);u=np.asarray(u,float)
    require(0<=a<=1 and abs(np.linalg.norm(u)-1)<1e-9 and x.shape[-1]==len(u),'symmetric bounded attenuation')
    return x-a*(x@u)[...,None]*u

@contextlib.contextmanager
def scoped(seed,u,a,mode,receipt,*,scalar=.70**.5):
    mask=typed_mask(seed);u=np.asarray(u,float)
    require(u.shape==mask.shape and np.max(abs(u[~mask]))<1e-9 and abs(np.linalg.norm(u)-1)<1e-9,'ONSET direction')
    require(mode in ('stock','partial','random','dose')and 0<=a<=1 and 0<scalar<=1,'bounded controls')
    state=weakref.WeakKeyDictionary()
    with phase_scope('phase_split',seed,receipt):
        pred=SpikingLanguageLoop.predict;dec=SpikingLanguageLoop.decoder_input
        @wraps(pred)
        def predict(self,cortical_out,token_ids,mode=None):
            phase=getattr(cortical_out,'language_onset',None)
            if type(phase)is bool:state[self]=phase
            return pred(self,cortical_out,token_ids,mode)
        @wraps(dec)
        def decode(self,vector):
            v=dec(self,vector)
            if state.get(self)is not True:return v
            q=torch.as_tensor(u,dtype=v.dtype,device=v.device)
            if mode=='stock':z=v
            elif mode=='dose':z=v*scalar
            else:z=v-a*(v@q).unsqueeze(-1)*q
            receipt.append(dict(kind='actual_onset_decode',mode=mode,before=float(v.detach().float().norm()),after=float(z.detach().float().norm()),a=a))
            return z
        SpikingLanguageLoop.predict=predict;SpikingLanguageLoop.decoder_input=decode
        try:yield
        finally:SpikingLanguageLoop.predict=pred;SpikingLanguageLoop.decoder_input=dec
