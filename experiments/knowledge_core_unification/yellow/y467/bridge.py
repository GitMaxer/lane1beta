"""Continuous measured field → existing sealed Y458 source chart; no identity selection.
Source address is only integrity witness. No lexical answer or native weight write.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from experiments.knowledge_core_unification.yellow.y458.chart import SourceChart
from experiments.knowledge_core_unification.hkb.bound_world import HOME

@dataclass(frozen=True)
class Bridge:
    generation:str
    chart_sha:str
    names:tuple
    field_bytes:bytes
    pinv_bytes:bytes
    q_bytes:bytes
    condition:float
    sha:str
    @classmethod
    def fit(cls,chart,lex,memory):
        if type(chart) is not SourceChart:raise ValueError('existing current Y458 chart required')
        chart.verify(lex,memory);names=chart.names
        cols=[]
        for name,pin in zip(names,chart.pins):
            q=QualifiedPacket.issue(memory,(*HOME,'sense','agent',name,'patient'));pin.verify(q,memory);cols.append(q.packet.h().ravel())
        F=np.stack(cols,axis=1);u,s,v=np.linalg.svd(F,full_matrices=False)
        if s[-1]<=1e-8*s[0] or len(names)>=64:raise ValueError('rank-deficient current field basis')
        inv=(v.T/s)@u.T;Q=chart.vectors()
        a=np.asarray(F,dtype='<f8').tobytes();b=np.asarray(inv,dtype='<f8').tobytes();c=np.asarray(Q,dtype='<f8').tobytes();h=sha256(a+b+c+chart.map_sha.encode()+memory.generation.encode()+str(names).encode()).hexdigest()
        return cls(memory.generation,chart.map_sha,names,a,b,c,float(s[0]/s[-1]),h)
    def matrices(self):
        n=len(self.names);return np.frombuffer(self.field_bytes,'<f8').reshape(256,n),np.frombuffer(self.pinv_bytes,'<f8').reshape(n,256),np.frombuffer(self.q_bytes,'<f8').reshape(64,n)
    def verify(self,chart,lex,memory):
        chart.verify(lex,memory)
        if (self.generation,self.chart_sha,self.names)!=(memory.generation,chart.map_sha,chart.names) or self.q_bytes!=chart.codes or self.sha!=sha256(self.field_bytes+self.pinv_bytes+self.q_bytes+self.chart_sha.encode()+self.generation.encode()+str(self.names).encode()).hexdigest():raise ValueError('altered/current chart bridge mismatch')
        F,P,Q=self.matrices()
        if not np.isfinite(F).all() or not np.isfinite(P).all() or np.max(abs(P@F-np.eye(len(self.names))))>1e-8 or np.max(abs(Q.T@Q-np.eye(len(self.names))))>1e-10:raise ValueError('invalid bridge basis')
    def context(self,pole,reference):
        Q=self.matrices()[2];x=pole.detach().cpu().double().numpy();r=np.asarray(reference,dtype=float)
        if x.shape!=(64,) or r.shape!=(64,) or not np.isfinite(x).all() or not np.isfinite(r).all():raise ValueError('invalid context pole')
        a=x-Q@(Q.T@x);b=r-Q@(Q.T@r);an=float(np.linalg.norm(a));bn=float(np.linalg.norm(b))
        if min(an,bn)<=1e-8:raise ValueError('degenerate stock context complement')
        delta=float(np.linalg.norm(a/an-b/bn))
        if delta>1e-6:raise ValueError('stock context differs from learned chart reference')
        return a/an,an,delta
    def transmit(self,pole,receipt,chart,lex,memory,qualified,pin,reference,*,neutral=False):
        self.verify(chart,lex,memory)
        if type(pin) is not PacketPin or type(receipt) is not Receipt or receipt.status!='qualified_observation' or receipt.values is None or receipt.generation!=self.generation or receipt.observed_slots!=receipt.assigned_slots or receipt.observed_positive!=receipt.required_positive or receipt.max_error is None or receipt.max_error>1e-4:raise ValueError('complete current physical field receipt required')
        pin.verify(qualified,memory);packet=qualified.validate(memory)
        if receipt.source_pin!=packet.source_pin or receipt.packet_sha!=packet.h_sha:raise ValueError('physical source receipt mismatch')
        F,P,Q=self.matrices();r=np.frombuffer(receipt.values,'<f8')
        if r.shape!=(256,) or not np.isfinite(r).all():raise ValueError('actual measured field required')
        # Independent factual integrity check only: never replace r with this
        # known field or select a source coordinate from its address.
        err=float(np.max(abs(r-packet.h().ravel())))
        if err>1e-4 or abs(err-receipt.max_error)>1e-12:raise ValueError('measured field integrity receipt mismatch')
        coef=P@r;d=Q@coef
        if not np.isfinite(d).all() or np.linalg.norm(d)<=1e-8:raise ValueError('degenerate actual measured direction')
        # Same fixed chart complement and alpha as Y458, no argmax, no source
        # name/index selection. Constant neutral mixes all registered codes.
        ctx,cn,delta=self.context(pole,reference);source=Q@np.ones(len(self.names)) if neutral else d;source=source/np.linalg.norm(source)
        y=np.sqrt(.5)*ctx+np.sqrt(.5)*source;out=torch.from_numpy(y.copy()).to(pole)
        pin.verify(qualified,memory);self.verify(chart,lex,memory)
        return out,dict(bridge_sha=self.sha,chart_sha=self.chart_sha,coefficient=coef.tolist(),field_residual=float(np.linalg.norm(F@coef-r)),context_norm=cn,context_delta=delta,actual_chart_coords=(Q.T@out.detach().cpu().double().numpy()).tolist(),field_error=receipt.max_error,native_sha=receipt.native_sha,source_pin=receipt.source_pin,neutral=neutral)
