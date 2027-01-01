"""Experimental composition; P75 proposal is not a P58 current source grant.
Archive role annotations are explicit external fixture evidence, not learned semantics.
"""
from dataclasses import dataclass
import torch
from registration import req,tsha,row_sha
from typed import TypedStats,KINDS
from impact import ranked
from ziwago.cognition.language.parts.readout_math import ReadoutMath

@dataclass(frozen=True)
class EnrolledRole:
    receipt:object
    full_ids:tuple
    sites:tuple
    ids:tuple
    origin:str

class Evidence:
    def __init__(self,items):
        self.items={(e.receipt.scope,e.receipt.occurrence_id):e for e in items}
        req(len(self.items)==len(items),'unique externally witnessed source occurrences')
    def require(self,packet):
        e=self.items.get(packet.scope_key)
        req(type(e)is EnrolledRole and e.receipt==packet.receipt and e.full_ids==packet.full_ids and e.sites==packet.sites and e.ids==packet.selected_ids and bool(e.origin),'independent exact source role witness absent')
        req(e.receipt.role in KINDS,'unsupported independent type')
        return e.receipt.role

class ArchiveTypedStats(TypedStats):
    """Reuse P69 ledger/storage and snapshot; substitute exact external archive
    role validator for P69's explicit agent:/recipient: raw-label fixture schema.
    """
    def __init__(self,session,evidence):
        super().__init__(session);self.evidence=evidence
    def note(self,packet,entry,before_usage,*,deranged_type):
        s=self.session;s._validate(s.owner,packet);r=self.evidence.require(packet)
        req(deranged_type in KINDS and entry.row not in self.entries and len(self.entries)+1==len(s.owner.w_ca3_attractors),'one role ledger update')
        req(s._entries.get(packet.scope_key) is entry and entry.packet.witness==packet.witness and row_sha(s.owner,entry.row)==entry.row_sha,'actual current event row evidence')
        delta=s.owner.sdr_column_usage-before_usage
        req(torch.equal(delta,(s.owner.w_ca3_sdr[entry.row]>0).float()*.25),'unmatched actual source-only delta')
        local={**self.local,r:self.local[r]+delta};wrong={**self.deranged,deranged_type:self.deranged[deranged_type]+delta}
        req(all(torch.equal(sum((v-self.base for v in group.values()),self.base.clone()),s.owner.sdr_column_usage) for group in (local,wrong)),'unaccounted global usage')
        self.local=local;self.deranged=wrong
        self.count[r]+=1;self.wrong_count[deranged_type]+=1
        self.mass[r]+=float(delta.sum());self.wrong_mass[deranged_type]+=float(delta.sum())
        self.entries[entry.row]=(r,deranged_type,tsha(delta))
    def typed_view(self,packet):
        s=self.session;s._validate(s.owner,packet);r=self.evidence.require(packet)
        req(len(self.entries)==len(s.owner.w_ca3_attractors) and all(torch.equal(sum((u-self.base for u in group.values()),self.base.clone()),s.owner.sdr_column_usage) for group in (self.local,self.deranged)),'stale type ledger')
        e=s._entries.get(packet.scope_key)
        req(e is not None and e.packet.witness==packet.witness and self.entries[e.row][0]==r and row_sha(s.owner,e.row)==e.row_sha,'no current registered type row')
        return r,self.local[r].clone(),self.deranged[r].clone()

class PositionedProposal:
    """P75 exact prototype role decision plus untyped occurrence indices.
    No witness, registered row or evaluator labels accepted by proposal API.
    """
    def __init__(self,grammar,model,known):
        self.grammar=grammar;self.model=model;self.known=known
    def propose(self,full_ids):
        f=self.grammar.detect(full_ids)
        if f is None or (f.voice,f.verb) not in self.known:return None
        proposed=self.model.propose(f)
        if proposed is None:return None
        rows={}
        for i in range(2):
            a,b=self.model.scores(f,i);r=KINDS[int(b>a)]
            req(abs(a-b)>=self.model.margin and proposed[r]==f.spans[i],'P75 positional proposal parity')
            rows[r]=(f.positions[i],f.spans[i])
        req(set(rows)==set(KINDS),'complementary proposal')
        return rows

class Gate:
    def __init__(self,session,stats,proposal):
        self.s=session;self.stats=stats;self.proposal=proposal;self.scope_reads=0;self.typed_math=0
    def read(self,owner,p):
        # Gate is entirely read-only; it must not allocate a row or type statistic.
        before=self.s.snapshot();before_stats=self.stats.snapshot()
        try:
            self.s._validate(owner,p);role=self.stats.evidence.require(p)
            candidate=self.proposal.propose(p.full_ids)
            req(candidate is not None,'no known source-supported role proposal')
            req(candidate.get(role)==(p.sites,p.selected_ids),'proposed role/sites mismatch independent evidence')
            r,local,wrong=self.stats.typed_view(p);req(r==role,'role ledger mismatch')
        except (ValueError,TypeError,KeyError) as ex:
            assert self.s.snapshot()==before and self.stats.snapshot()==before_stats
            return dict(status='REFUSED',reason=str(ex),execution_permitted=False)
        actual=self.s.scoped_read(owner,p,full_sdr=True);self.scope_reads+=1
        entry=self.s._entries[p.scope_key];row=entry.row
        q=self.s.anchor(p);sd=ReadoutMath.compute_cortical_sdr2048(list(p.full_ids))
        old=owner.clone([row]);scores={}
        for mode,u in [('global',owner.sdr_column_usage),('typed',local),('deranged',wrong)]:
            z=ranked(old,q,sd,usage=u,protected_row=0)
            req(z['winner']==0 and z['returned_sha']==actual[1],'typed diagnostic row unavailable or changed actual physical row')
            scores[mode]=z['row_score'];self.typed_math+=1
        req(scores['global']==actual[2],'actual scoped global score mismatch')
        req(actual[0]==row and self.s.snapshot()==before and self.stats.snapshot()==before_stats,'typed read mutated or changed native source row')
        return dict(status='TYPED_DIAGNOSTIC',execution_permitted=False,row=row,role=role,scores=scores,anchor=actual[1])
