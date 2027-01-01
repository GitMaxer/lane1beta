"""Measured physical field -> continuous independent navigation code.
Current HKB field matrix establishes geometry only; no answer or token target.
Never select a source code by identity at inference; derive from receipt values.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.hkb.bound_world import HOME

@dataclass(frozen=True)
class FieldChart:
    generation:str
    names:tuple
    field_pinv:bytes
    basis:bytes
    condition:float
    sha:str
    @classmethod
    def fit(cls,memory,names):
        names=tuple(sorted(names));cols=[QualifiedPacket.issue(memory,(*HOME,'sense','agent',n,'patient')).packet.h().ravel() for n in names]
        f=np.stack(cols,axis=1);u,s,v=np.linalg.svd(f,full_matrices=False)
        if s[-1]<=1e-8*s[0] or len(names)>=64:raise ValueError('rank-deficient field chart')
        inv=(v.T/s)@u.T;rng=np.random.default_rng(276462);q,_=np.linalg.qr(rng.normal(size=(64,len(names))))
        a=np.asarray(inv,dtype='<f8').tobytes();b=np.asarray(q,dtype='<f8').tobytes();h=sha256(a+b+memory.generation.encode()+str(names).encode()).hexdigest()
        return cls(memory.generation,names,a,b,float(s[0]/s[-1]),h)
    def transport(self,pole,receipt,memory,qualified,pin,*,neutral=False,alpha=2**-.5):
        if type(receipt) is not Receipt or receipt.status!='qualified_observation' or receipt.values is None or receipt.generation!=self.generation or memory.generation!=self.generation:raise ValueError('current physical field receipt required')
        if type(pin) is not PacketPin:raise ValueError('independent source pin required')
        pin.verify(qualified,memory);packet=qualified.validate(memory)
        if receipt.source_pin!=packet.source_pin or receipt.packet_sha!=packet.h_sha:raise ValueError('physical receipt source mismatch')
        if self.sha!=sha256(self.field_pinv+self.basis+self.generation.encode()+str(self.names).encode()).hexdigest():raise ValueError('altered chart')
        inv=np.frombuffer(self.field_pinv,'<f8').reshape(len(self.names),256);Q=np.frombuffer(self.basis,'<f8').reshape(64,len(self.names));v=np.frombuffer(receipt.values,'<f8');coef=inv@v
        # No identity index lookup. All actual measured coordinates determine code.
        s=Q[:,0] if neutral else Q@coef;sn=np.linalg.norm(s);p=pole.detach().cpu().double().numpy();c=p-Q@(Q.T@p);cn=np.linalg.norm(c)
        if min(sn,cn)<=1e-8 or not np.isfinite(sn+cn):raise ValueError('degenerate context or measured source')
        u=np.sqrt(1-alpha*alpha)*c/cn+alpha*s/sn;return torch.from_numpy(u.copy()).to(pole),dict(chart_sha=self.sha,coefficient=coef.tolist(),context_norm=float(cn),source_norm=float(sn),neutral=neutral,field_error=receipt.max_error,source_pin=receipt.source_pin,native_sha=receipt.native_sha)
