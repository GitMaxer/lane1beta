"""Experimental, detached role-local usage ledger over native global accounting."""
import re
import torch
from registration import req,row_sha,tsha
from pilot_scope import LiteralOccurrence
KINDS=('AGENT','RECIPIENT')
PAT=re.compile(rb'^agent: ([a-z ]+); recipient: ([a-z ]+)\.$')

def literal_type(receipt):
    req(type(receipt) is LiteralOccurrence and receipt.role in KINDS,'unknown type')
    m=PAT.fullmatch(receipt.raw)
    req(m is not None,'unrecognized independent source type syntax')
    expected=1+KINDS.index(receipt.role)
    req(m.span(expected)==(receipt.start,receipt.end) and m.group(expected).decode()==receipt.identity,'supplied type conflicts with exact literal field')
    return receipt.role

class TypedStats:
    """Independent diagnostics, never actual global counter replacement or an authority grant."""
    def __init__(self,session):
        self.session=session
        self.base=session.owner.sdr_column_usage.detach().clone()
        self.local={r:self.base.clone() for r in KINDS}
        self.deranged={r:self.base.clone() for r in KINDS}
        self.entries={}
        self.count={r:0 for r in KINDS}
        self.wrong_count={r:0 for r in KINDS}
        self.mass={r:0. for r in KINDS};self.wrong_mass={r:0. for r in KINDS}
    def note(self,packet,entry,before_usage,*,deranged_type):
        s=self.session;r=literal_type(packet.receipt);s._validate(s.owner,packet)
        req(deranged_type in KINDS and entry.row not in self.entries and len(self.entries)+1==len(s.owner.w_ca3_attractors),'one role ledger update')
        req(s._entries.get(packet.scope_key) is entry and entry.packet.witness==packet.witness and row_sha(s.owner,entry.row)==entry.row_sha,'actual current event row evidence')
        delta=s.owner.sdr_column_usage-before_usage
        expected=(s.owner.w_ca3_sdr[entry.row]>0).float()*.25
        req(torch.equal(delta,expected),'unmatched actual source-only delta')
        local={**self.local,r:self.local[r]+delta}
        wrong={**self.deranged,deranged_type:self.deranged[deranged_type]+delta}
        global_local=sum((u-self.base for u in local.values()),self.base.clone())
        global_wrong=sum((u-self.base for u in wrong.values()),self.base.clone())
        req(torch.equal(global_local,s.owner.sdr_column_usage) and torch.equal(global_wrong,s.owner.sdr_column_usage),'full global usage not accounted')
        self.local=local;self.deranged=wrong
        self.count[r]+=1;self.wrong_count[deranged_type]+=1
        self.mass[r]+=float(delta.sum());self.wrong_mass[deranged_type]+=float(delta.sum())
        self.entries[entry.row]=(r,deranged_type,tsha(delta))
    def snapshot(self):
        return (tuple(tsha(self.local[r]) for r in KINDS),tuple(tsha(self.deranged[r]) for r in KINDS),tuple(sorted(self.entries.items())),
                tuple(self.count.items()),tuple(self.wrong_count.items()),tuple(self.mass.items()),tuple(self.wrong_mass.items()))
    def typed_view(self,packet):
        s=self.session;r=literal_type(packet.receipt);s._validate(s.owner,packet)
        req(len(self.entries)==len(s.owner.w_ca3_attractors) and all(torch.equal(sum((u-self.base for u in group.values()),self.base.clone()),s.owner.sdr_column_usage) for group in (self.local,self.deranged)),'typed usage ledger stale')
        e=s._entries.get(packet.scope_key)
        req(e is not None and e.packet.witness==packet.witness and self.entries[e.row][0]==r and row_sha(s.owner,e.row)==e.row_sha,'current typed occurrence row required')
        return r, self.local[r].clone(),self.deranged[r].clone()
