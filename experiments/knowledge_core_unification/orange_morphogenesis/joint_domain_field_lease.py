"""M135 joint current cue and physical-observation qualification.

No default choice of an ambiguous cue candidate. An independently
admitted physical pair must witness exactly one candidate, with same
current inventory field/proof; both trusted process owners agree.
Detachable native widened afferent, no direct Mesh or logits. Generation
change is explicit M-only refresh or fail-closed physical withdrawal.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .physical_domain_inventory import DomainReceipt
from .cue_domain_ledger import CandidateSet
from .prepared_physical_domains import DomainAuthority
from .prepared_cue_domain_ledger import CueAuthority
from .widened_dendrite import WidenedDendrite
from .live_field_lease import LiveLease
from .live_field_rebind import replace_field

def qualify(domain_authority,cue_authority,domain_receipt,candidate,raw0,raw1,cue,*,domain_pin,cue_pin):
    if type(domain_authority)is not DomainAuthority or type(cue_authority)is not CueAuthority:return None
    if type(domain_receipt)is not DomainReceipt or type(candidate)is not CandidateSet:return None
    if domain_authority.pin()!=domain_pin or cue_authority.pin()!=cue_pin or domain_pin.geometry!=cue_pin.geometry or domain_pin.inventory!=cue_pin.inventory:return None
    field=domain_authority.resolve(domain_receipt,raw0,raw1,expected_pin=domain_pin,expected_receipt=domain_receipt.digest())
    if field is None:return None
    support,temp,max_candidates=candidate.policy
    rows=cue_authority.requalify(candidate,cue,expected_pin=cue_pin,expected_candidate=candidate.digest(),min_support=support,temp=temp,max_candidates=max_candidates)
    if rows is None:return None
    matched=[r for r in rows if r[0]==domain_receipt.domain]
    if len(matched)!=1 or matched[0][2]!=field or matched[0][3]!=domain_receipt.proof or not matched[0][4]:return None
    return field

@dataclass
class JointLease:
    physical:LiveLease
    domain_authority:DomainAuthority
    cue_authority:CueAuthority
    domain_pin:object
    cue_pin:object
    candidate:CandidateSet
    def close(self):return self.physical.close()
    def enforce(self,raw0,raw1,cue):
        l=self.physical
        if not l.active:return False
        f=qualify(self.domain_authority,self.cue_authority,l.receipt,self.candidate,raw0,raw1,cue,domain_pin=self.domain_pin,cue_pin=self.cue_pin)
        if f is None:self.close();return False
        if any(c.dendrite is not d for c,d in zip(l.columns,l.active_owners)):raise ValueError('changed physical owner')
        return True
    def refresh(self,receipt,candidate,raw0,raw1,cue,*,gain):
        l=self.physical
        if not l.active:return False
        dp=self.domain_authority.pin();cp=self.cue_authority.pin()
        if (dp,cp)==(self.domain_pin,self.cue_pin):raise ValueError('joint generation has not changed')
        if type(receipt)is not DomainReceipt or type(candidate)is not CandidateSet or receipt.pair_pin!=l.receipt.pair_pin or receipt.domain!=l.receipt.domain or candidate.cue_pin!=self.candidate.cue_pin or candidate.policy!=self.candidate.policy:
            self.close();return False
        f=qualify(self.domain_authority,self.cue_authority,receipt,candidate,raw0,raw1,cue,domain_pin=dp,cue_pin=cp)
        if f is None:self.close();return False
        if not replace_field(l,f,gain):return False
        l.receipt=receipt;self.candidate=candidate;self.domain_pin=dp;self.cue_pin=cp;return True

def begin_joint(columns,domain_authority,cue_authority,receipt,candidate,raw0,raw1,cue,*,seed,gain,pretrained=None):
    if type(domain_authority)is not DomainAuthority or type(cue_authority)is not CueAuthority:return None
    dp=domain_authority.pin();cp=cue_authority.pin()
    f=qualify(domain_authority,cue_authority,receipt,candidate,raw0,raw1,cue,domain_pin=dp,cue_pin=cp)
    if f is None or len(f) not in (256,512) or np.linalg.norm(f)<=1e-12:return None
    columns=tuple(columns);stock=tuple(c.dendrite for c in columns)
    if not columns:return None
    staged=tuple(WidenedDendrite(d,torch.as_tensor(f,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=None if pretrained is None else pretrained[i]) for i,d in enumerate(stock))
    if domain_authority.pin()!=dp or cue_authority.pin()!=cp:return None
    for c,w in zip(columns,staged):c.dendrite=w
    return JointLease(LiveLease(columns,stock,staged,receipt),domain_authority,cue_authority,dp,cp,candidate)
