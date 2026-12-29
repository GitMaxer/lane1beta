"""Wave-qualified multiple read trajectories per stable fact position."""
import math
import torch
from credit import Anchor,Bank,NativeCredit,req

class DualBank(Bank):
    def __init__(self,cap=48,threshold=.2):
        super().__init__(cap)
        req(type(threshold)is float and math.isfinite(threshold)and 0<threshold<1,"fixed residual threshold")
        self.threshold=threshold;self.alternate_receipts=[]
    def propose(self,key,source,target,read,qualified):
        if key not in self.active:return super().propose(key,source,target,read,qualified)
        primary=self.active[key]
        req(not self.closed and primary.target==target and read.ndim==1 and bool(torch.isfinite(read).all()),"current canonical actual teacher")
        ak=("alternate",*key)
        if ak in self.active or ak in self.pending:return "existing_dual"
        if not qualified:return "not_qualified"
        if len(self.active)+len(self.pending)>=self.cap:return "cap"
        req(float(read.norm())>0,"nonzero candidate")
        x=(read.detach()/read.norm()).clone()
        u=primary.read.double();v=x.double()
        residual=float((v-u*(v@u)/(u@u)).norm())
        req(0<=residual<=1.00001,"finite orthogonal innovation")
        if residual<=self.threshold:return "same_trajectory"
        self.pending[ak]=Anchor(key,source,target,x)
        self.alternate_receipts.append(dict(position=key[-1],residual=residual))
        return "pending_alternate"

class DualCredit(NativeCredit):
    def __init__(self,core,writer,query,mode):
        req(mode=="hard","fixed P19 projected mode")
        super().__init__(core,writer,query,mode)
        self.bank=DualBank()
    def finish_wave(self,trace_events):
        r=super().finish_wave(trace_events)
        r.update(primary=sum(k[0]!="alternate"for k in self.bank.active),alternate=sum(k[0]=="alternate"for k in self.bank.active),alternate_receipts=list(self.bank.alternate_receipts))
        return r
