"""M210 explicitly adjudicated replacement of a context-bound measured
effect. Same source slot, new source proof, same observed cue/context.
Protected unrelated prior context responses. If geometry cannot support
the valid replacement without harm, old source is withdrawn and corrected
candidate remains unavailable. No claim independent intention detection.
"""
from dataclasses import dataclass,field
import numpy as np
from .context_effect_memory import ContextEffectMemory,ContextSource,ContextReceipt,norm
from .active_demonstration_authority import valid,seal
from .intervention_geometry import _pin
from .signed_effect_memory import _hex
@dataclass(frozen=True)
class ContextRevision:
    old_pin:str
    new_pin:str
    old_source_hash:str
    new_source_hash:str
    corrected:bool
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('context-effect-revision.v1',self.old_pin,self.new_pin,self.old_source_hash,self.new_source_hash,self.corrected))

def revise(memory,source,source_pin,replacement,*,expected,observed=(),max_update_norm=20.):
    if type(memory)is not ContextEffectMemory:raise ValueError('bad context owner')
    with memory._lock:
        if expected!=memory._pin or source not in memory._rows or memory._rows[source].source_pin!=source_pin:raise ValueError('stale or foreign revision')
        old=memory._rows[source]
        if type(replacement)is not ContextSource or not valid(replacement,replacement.digest()) or replacement.source!=source or replacement.source_pin==source_pin or not _hex(replacement.source_pin) or replacement.cue!=old.cue or replacement.contexts!=old.contexts or len(replacement.effect)!=len(old.effect) or not np.isfinite(replacement.effect).all():
            raise ValueError('replacement must be adjudicated same context and new evidence')
        if not np.isfinite(max_update_norm) or max_update_norm<=0:raise ValueError('bad correction bound')
        other={k:v for k,v in memory._rows.items() if k!=source}
        protect=[memory._key(r.cue,z) for r in other.values() for z in r.contexts];contexts=list(old.contexts)
        observed=tuple(observed)
        if len(observed)>4096:raise ValueError('bounded prior observations')
        for r,c,z in observed:
            if type(r)is not ContextReceipt or memory.resolve(r,c,z,expected=expected,expected_encoder=memory._ep,expected_receipt=r.digest()) is None:raise ValueError('unqualified prior context')
            cc,zz=norm(c,memory._width),norm(z,memory._width)
            if r.source_hash==old.digest():contexts.append(zz)
            else:protect.append(memory._key(cc,zz))
        A=np.stack(protect) if protect else np.zeros((0,memory._W.shape[0]))
        B=np.stack([memory._key(old.cue,z) for z in contexts]);prev=A@memory._W
        y=np.repeat(np.asarray(replacement.effect)[None,:],len(B),axis=0);before=B@memory._W
        if len(A):
            _,s,V=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>max(A.shape)*np.finfo(float).eps*max(1.,s[0])));Q=V[:rank].T;P=B-(B@Q)@Q.T
        else:P=B
        delta=np.zeros_like(memory._W);success=False
        if np.linalg.norm(P)>1e-8:
            w=np.linalg.pinv(P,rcond=1e-10)@(y-before)
            if np.linalg.norm(w)<=max_update_norm and np.max(abs(B@(memory._W+w)-y))<1e-7:delta=w;success=True
        W=memory._W+delta;err=float(np.max(abs(A@W-prev))) if len(A) else 0.
        if err>1e-8:raise ValueError('protected context changed')
        retired=dict(memory._retired)
        if success:other[source]=replacement
        else:retired[source]=(old.cue,tuple(contexts))
        memory._rows=other;memory._retired=retired;memory._W=W;memory._epoch+=1;memory._publish()
        memory._last_revision=seal(ContextRevision(expected,memory._pin,old.digest(),replacement.digest(),success))
        return dict(pin=memory._pin,corrected=success,source_withdrawn=not success,protected_error=err,protected_contexts=len(A),before_error=float(np.mean((before-y)**2)),after_error=float(np.mean((B@W-y)**2)),update_norm=float(np.linalg.norm(delta)))
