"""Opt-in detached input geometry; no changes to native runtime or logits."""
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
from multimodal import LABELS,TypingCore,Packet,Receipt

def hash_vector(x):
    return sha256(np.asarray(x,dtype="<f4").tobytes()).hexdigest()

@dataclass(frozen=True)
class Route:
    status:str
    mode:str
    input_sha:str
    output_sha:str
    applied_degrees:float
    admitted_channels:tuple[str,...]
    packet_pin:str
    model_pin:str
    execution_permitted:bool=False

class DendriticCandidate:
    """Fixed label-basis proposal at the sensory boundary.

    The basis does not index tokens or answers. All non-stock arms preserve the
    exact same input-specific norm/angle; sham is independently seeded, opposite
    negates the actual typed tangent. Unknown or conflicting source falls back.
    """
    def __init__(self,seed=8237,degrees=15.):
        if type(seed) is not int or type(degrees) not in (int,float) or not 0<degrees<=20:
            raise ValueError("fixed bounded input perturbation")
        rng=np.random.default_rng(seed)
        self.basis=np.linalg.qr(rng.normal(size=(64,64)))[0]
        self.sham=np.linalg.qr(rng.normal(size=(64,64)))[0]
        self.degrees=float(degrees)

    def apply(self,x,core,packet,receipt,mode,*,grant=False,labels=None):
        if mode not in ("stock","typed","sham","opposite") or type(grant) is not bool:
            raise ValueError("explicit experimental mode")
        if type(core) is not TypingCore or type(packet) is not Packet or type(receipt) is not Receipt:
            raise TypeError("candidate receipt")
        a=np.asarray(x)
        if a.shape!=(64,) or a.dtype!=np.float32 or not np.isfinite(a).all() or np.linalg.norm(a)<1e-8:
            raise ValueError("finite native 64D FP32 vector")
        if labels is None:labels=LABELS
        if type(labels) is not tuple or len(set(labels))!=len(labels) or not all(l in LABELS for l in labels):
            raise ValueError("explicit candidate channel list")
        sh=hash_vector(a)
        def done(st,y,channels=(),degrees=0.):
            return y,Route(st,mode,sh,hash_vector(y),float(degrees),channels,packet.pin,core.pin)
        if not core.current(packet,receipt) or receipt.authority or receipt.execution_permitted:
            return done("stale_or_foreign",a.copy())
        cells=[c for c in receipt.cells if c.label in labels]
        if mode=="stock":return done("stock",a.copy())
        if not grant:return done("no_grant",a.copy())
        if any(c.status=="conflict" for c in cells):return done("conflict",a.copy())
        selected={c.label:c.sign for c in cells if c.sign}
        if not selected:return done("unknown",a.copy())
        c=np.array([selected.get(l,0) for l in LABELS],float)
        u=a.astype(float);norm=np.linalg.norm(u);u/=norm
        axis=(self.sham if mode=="sham" else self.basis)@c
        if mode=="opposite":axis=-axis
        tangent=axis-u*(u@axis);tn=np.linalg.norm(tangent)
        if tn<1e-10:return done("degenerate_tangent",a.copy())
        angle=math.radians(self.degrees)
        y=(norm*(math.cos(angle)*u+math.sin(angle)*tangent/tn)).astype(np.float32)
        # Match physical input magnitude to FP32 tolerance, measure actual angle.
        cos=float((a.astype(float)@y.astype(float))/(np.linalg.norm(a.astype(float))*np.linalg.norm(y.astype(float))))
        measured=math.degrees(math.acos(max(-1.,min(1.,cos))))
        if abs(measured-self.degrees)>1e-3 or abs(np.linalg.norm(y)-np.linalg.norm(a))>1e-4*norm:
            raise RuntimeError("unmatched input geometry")
        return done("candidate_applied",y,tuple(sorted(selected)),measured)
