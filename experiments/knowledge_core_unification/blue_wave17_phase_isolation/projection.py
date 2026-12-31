"""Same-budget physical phase separation in native W.

Use the actual cortical_out.language_onset flag, which stock SLL already uses
for recurrence reset. It is not a target token, correct role or EOS oracle.
Symmetric complementary coordinate projectors act identically on decoder read
and transpose credit, preserving physiological features and all vocabulary
columns (no candidate mask). Fixed random balanced within existing typed blocks;
no train/held target selection. Same-dimension static and source-sham controls.
Experimental class-scoped hooks on one disposable Flat; no production edits.
"""
import contextlib,weakref
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop

BLOCKS=(64,64,256,128,4)
MODES=('stock','shared_half','phase_split','source_sham')
def require(ok,msg):
 if not ok:raise ValueError(msg)

def typed_mask(seed,blocks=BLOCKS):
 require(type(seed)is int and 0<=seed<2**32 and all(type(n)is int and n>0 and n%2==0 for n in blocks),'fixed typed block mask')
 rng=np.random.default_rng(seed);v=[]
 for n in blocks:
  a=np.zeros(n,dtype=np.bool_);a[rng.permutation(n)[:n//2]]=True;v.extend(a.tolist())
 return np.asarray(v,dtype=np.bool_)

def apply_mask(vector,mask,phase,mode,sham_bit=None):
 require(mode in MODES and type(phase)is bool and vector.shape[-1]==len(mask),'typed phase vector')
 if mode=='stock':return vector
 bit=True if mode=='shared_half' else phase if mode=='phase_split' else sham_bit
 require(type(bit)is bool,'phase assignment')
 selected=mask if bit else ~mask
 return vector*torch.as_tensor(selected,dtype=vector.dtype,device=vector.device)

def _apply_learned(vector,projectors,phase):
    require(type(phase)is bool and vector.shape[-1]==sum(len(p)for p in projectors),'valid learned phase read')
    out=[];offset=0
    for p in projectors:
        d=len(p);x=vector[...,offset:offset+d];offset+=d;P=torch.as_tensor(p,dtype=vector.dtype,device=vector.device);y=x@P;out.append(y if phase else x-y)
    return torch.cat(out,dim=-1)

@contextlib.contextmanager
def scoped(mode,seed,receipt,*,projectors=None):
 require(mode in MODES or mode=='phase_learned','projection mode');projection=mode;mask=typed_mask(seed)
 if mode=='phase_learned':
    require(type(projectors)is tuple and tuple(len(p)for p in projectors)==BLOCKS,'typed learned phase matrices')
    for p in projectors:require(np.isfinite(p).all() and np.max(abs(p-p.T))<1e-9 and np.max(abs(p@p-p))<1e-9 and abs(np.trace(p)-len(p)/2)<1e-8,'symmetric rank-half projection')
 else:require(projectors is None,'unexpected learned projection')
 def project(v,phase,bit):return _apply_learned(v,projectors,phase)if projection=='phase_learned'else apply_mask(v,mask,phase,projection,bit)
 owner=weakref.WeakKeyDictionary();original_pred=SpikingLanguageLoop.predict;original_learn=SpikingLanguageLoop.learn;original_dec=SpikingLanguageLoop.decoder_input
 @wraps(original_pred)
 def predict(self,cortical_out,token_ids,mode=None):
    phase=getattr(cortical_out,'language_onset',None)
    if type(phase)is not bool or not getattr(self,'requires_prediction_credit',False):return original_pred(self,cortical_out,token_ids,mode)
    require(self.d_features==len(mask)and getattr(self,'decoder_axis',None)is None,'profile phase projection requires native unprojected 516D coincidence')
    previous=owner.get(self);sham_bit=None
    if phase:
        # Only the source-sham requires a source assignment. The real
        # free native path need not populate presented_input; its actual
        # physical Router frame is the source observation.
        if projection=='source_sham':
            frames=tuple(getattr(cortical_out,'zone_event_frames',()));require(bool(frames),'actual native source frame')
            raw=getattr(frames[0],'router_input',None);require(isinstance(raw,torch.Tensor),'actual native router source')
            h=sha256(raw.detach().float().cpu().contiguous().numpy().tobytes()).digest();sham_bit=bool(h[0]&1)
        else:sham_bit=False
    elif previous is not None:sham_bit=previous[1]
    require(type(sham_bit)is bool,'continuation must follow actual native onset')
    owner[self]=(phase,sham_bit)
    try:
        scores=original_pred(self,cortical_out,token_ids,mode)
        r=self.last_features.detach().float();z=project(r,phase,sham_bit);receipt.append(dict(phase=phase,sham_bit=sham_bit,raw_norm=float(r.norm()),projected_norm=float(z.norm()),eventful=bool(self.last_spike_nonzero),vocab=int(scores.numel())))
        return scores
    except BaseException:
        if previous is None:owner.pop(self,None)
        else:owner[self]=previous
        raise
 @wraps(original_learn)
 def learn(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
    if getattr(self,'requires_prediction_credit',False):
        state=owner.get(self);phase=getattr(cortical_out,'language_onset',None);require(state is not None and type(phase)is bool and state[0] is phase,'native forward/credit phase mismatch')
    return original_learn(self,cortical_out,target_token,token_ids,task_modulation,modulators)
 @wraps(original_dec)
 def decode(self,vector):
    v=original_dec(self,vector);state=owner.get(self)
    if state is None or not getattr(self,'requires_prediction_credit',False):return v
    phase,bit=state;require(getattr(self,'decoder_axis',None)is None,'noncommuting prior decoder axis');return project(v,phase,bit)
 SpikingLanguageLoop.predict=predict;SpikingLanguageLoop.learn=learn;SpikingLanguageLoop.decoder_input=decode
 try:yield mask
 finally:SpikingLanguageLoop.predict=original_pred;SpikingLanguageLoop.learn=original_learn;SpikingLanguageLoop.decoder_input=original_dec
