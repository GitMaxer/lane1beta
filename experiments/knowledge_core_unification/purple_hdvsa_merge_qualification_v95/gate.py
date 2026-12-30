"""Experimental source-only separation/completion policy over actual Bank/PilotScope.

No archive label is a real native source grant. Fixture capabilities below qualify
only a disposable component test; production use must supply independent current
source/fact-role authority, which P89 did not capture.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
import torch
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease
from writer import Bank
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from extract import FIELDS,tensor,req,sha
THRESHOLD=.985

@dataclass(frozen=True)
class Observation:
    wave:int
    lesson:int
    key:str
    receipt:LiteralOccurrence
    prompt_ids:tuple
    source_sites:tuple
    source_ids:tuple
    stimulus_ids:tuple
    q_bytes:bytes
    cleanup_q_bytes:bytes
    cleanup_sdr_bytes:bytes
    @property
    def id(self):return self.receipt.occurrence_id
    @property
    def q(self):return torch.from_numpy(np.frombuffer(self.q_bytes,dtype=np.float32).copy())
    @property
    def cleanup_q(self):return torch.from_numpy(np.frombuffer(self.cleanup_q_bytes,dtype=np.float32).copy())
    @property
    def cleanup_sdr(self):return torch.from_numpy(np.frombuffer(self.cleanup_sdr_bytes,dtype=np.float32).copy())

@dataclass(frozen=True,eq=False)
class FixtureGrant:
    observation:Observation
    mode:str # NEW_HYPOTHESIS or EQUIVALENT_OBSERVATION
    prior:Observation|None
    fixture_only:bool=True

@dataclass(frozen=True)
class Entry:
    row:int
    first:Observation
    anchor_sha:str

def row_digest(bank,i):
    return tuple(sha(getattr(bank,k)[i].detach().cpu().contiguous().numpy().tobytes()) for k in FIELDS[:3])

class Gate:
    def __init__(self,owner,registry,observations,grants):
        req(type(owner)is Bank and not len(owner.w_ca3_attractors),'isolated pristine Bank')
        self.owner=owner;self.registry=registry;self.scope=PilotScope(owner,registry,capacity=32)
        self.rows=();self.entries={};self.seen={};self.observations={o.id:o for o in observations}
        # No default inference from source equality or scores. Explicit fixture
        # grants must be independently predeclared and match exact observations.
        self.grants={g.observation.id:g for g in grants}
        req(len(self.observations)==len(observations) and len(self.grants)==len(grants),'unique exact fixture items')
        self.writes=0
    def snapshot(self):
        return (self.owner.digest(),tuple(x.receipt.occurrence_id for x in self.rows),tuple(sorted((k,e.row,e.first.id,e.anchor_sha) for k,e in self.entries.items())),
                tuple(sorted(self.seen.items())),self.registry.epoch,self.writes)
    def current(self,o):
        return (type(o)is Observation and self.observations.get(o.id)is o and self.registry._occ.get(o.id)is o.receipt and self.registry.current(o.receipt))
    def process(self,owner,o,grant,*,inject_failure=False):
        before=self.snapshot()
        def pending(reason,score=None):
            req(self.snapshot()==before,'pending changed native bank/sidecar')
            return dict(status='PENDING',reason=reason,row=None,similarity=score,execution_permitted=False)
        try:self.scope.check(owner)
        except ValueError:return pending('FOREIGN_OR_CLOSED_OWNER')
        if not self.current(o):return pending('NO_CURRENT_EXACT_OBSERVATION')
        if type(grant)is not FixtureGrant or not grant.fixture_only or self.grants.get(o.id)is not grant or grant.observation is not o:
            return pending('NO_EXPLICIT_CURRENT_FIXTURE_GRANT')
        key=o.receipt.key;prior=self.entries.get(key)
        if o.id in self.seen:
            # Exact same observed event, not a new later exposure. Do not write
            # or count new evidence twice, and never turn replay into a grant.
            if prior is None or not self.current(prior.first):return pending('REPLAY_PRIOR_REVOKED')
            req(self.seen[o.id]==prior.row and sha(owner.w_ca3_attractors[prior.row].numpy().tobytes())==prior.anchor_sha,'unchanged exact replay row')
            req(self.snapshot()==before,'replay changed state')
            return dict(status='REPEAT',reason='EXACT_REGISTERED_EVENT_PACKET',row=prior.row,similarity=None,execution_permitted=False)
        q=o.q;expected=None
        if grant.mode=='NEW_HYPOTHESIS':
            if grant.prior is not None or prior is not None:return pending('NEW_EVENT_DOES_NOT_IMPLY_NEW_HYPOTHESIS')
            expected='APPEND'
        elif grant.mode=='EQUIVALENT_OBSERVATION':
            if prior is None or grant.prior is not prior.first or not self.current(grant.prior):return pending('NO_CURRENT_PRIOR_EQUIVALENCE')
            a,b=grant.prior,o
            if (a.receipt.key!=b.receipt.key or a.receipt.raw!=b.receipt.raw or a.prompt_ids!=b.prompt_ids or a.source_sites!=b.source_sites or a.source_ids!=b.source_ids):
                return pending('ORDER_ROLE_SOURCE_MISMATCH')
            expected='MERGE'
        else:return pending('UNSUPPORTED_HYPOTHESIS_POLICY')
        choice,row=self.scope.choose(owner,self.rows,o.receipt,q.numpy())
        similarity=None if prior is None else float(owner.w_ca3_attractors[prior.row]@q)
        if choice!=expected or (expected=='MERGE' and row!=prior.row):
            return pending('SOURCE_EQUIVALENT_BUT_NATIVE_GEOMETRY_NOT_MERGE' if expected=='MERGE' else 'NEW_SOURCE_NOT_ELIGIBLE_FOR_APPEND',similarity)
        old_bank=capture_bank(owner);stage=self.scope.stage(owner,old_bank,self.rows,o.receipt,q.numpy(),list(o.stimulus_ids),[],1.)
        req(stage is not None and stage.status==expected and stage.row==row and not stage.execution_permitted,'actual source-only native staged writer')
        self.scope.validate_stage(owner,capture_bank(owner),self.rows,stage)
        # Exact native global usage increment from source IDs, not withheld
        # response IDs, regardless of split or merge.
        s=ReadoutMath.compute_cortical_sdr2048(list(o.stimulus_ids),normalize=False)
        req(torch.equal(stage.bank.sdr_column_usage,old_bank.sdr_column_usage+(s>0).float()*.25),'exact global source-only usage accounting')
        for i in range(len(self.rows)):
            if expected=='MERGE' and row==i:continue
            req(row_digest(stage.bank,i)==row_digest(old_bank,i),'unrelated native row changed')
        if expected=='APPEND':req(torch.equal(stage.bank.w_ca3_attractors[row],q),'native append altered observed physical anchor')
        else:req(torch.equal(stage.bank.w_ca3_attractors[row],old_bank.w_ca3_attractors[row]),'same-key native merge altered established anchor')
        old_fields={k:getattr(owner,k) for k in FIELDS};old_rows=self.rows;old_entries=self.entries;old_seen=self.seen;old_writes=self.writes
        try:
            for k in FIELDS:setattr(owner,k,getattr(stage.bank,k).detach().clone())
            if inject_failure:raise ValueError('injected post-native stage failure')
            self.rows=stage.rows
            if expected=='APPEND':self.entries={**self.entries,key:Entry(row,o,sha(q.numpy().tobytes()))}
            self.seen={**self.seen,o.id:row};self.writes+=1
            req(self.registry.epoch==before[4] and self.current(o) and owner.digest()==stage.result_digest,'exact current staged commit')
        except BaseException:
            for k,v in old_fields.items():setattr(owner,k,v)
            self.rows=old_rows;self.entries=old_entries;self.seen=old_seen;self.writes=old_writes
            req(self.snapshot()==before,'rollback changed source/bank')
            if inject_failure:return pending('INJECTED_STAGE_ROLLBACK',similarity)
            raise
        return dict(status=expected,reason='EXPLICIT_FIXTURE_HYPOTHESIS_POLICY',row=row,similarity=similarity,execution_permitted=False)
    def read(self,o,*,observed_cleanup=False,stock=False):
        if not self.current(o):return dict(authority=False,row=None,score=None,resonance=None,reason='NO_CURRENT_EXACT_OBSERVATION',execution_permitted=False)
        # Two measured geometry panels, both frozen actual P89 arrays.
        # writer: actual normalized memory q + source writer SDR derived from
        # captured observed stimulus IDs. cleanup: actual original native
        # pre-write CA3 cleanup q and SDR, not a new physical forward pass.
        q=o.cleanup_q if observed_cleanup else o.q
        sdr=o.cleanup_sdr if observed_cleanup else ReadoutMath.compute_cortical_sdr2048(list(o.stimulus_ids))
        before=self.snapshot()
        with ReadLease(self.owner,self.scope,self.rows) as lease:
            d=lease.cleanup(self.owner,o.receipt.raw.decode(),None if stock else o.receipt,q,sdr)
            transformed_row=None;transformed_res=None;trace_status='no_authority';trace_cue_count=0
            if d.authority:
                row,res,reason=lease.resolve(self.owner,d.vector,d.receipt)
                req(row==d.receipt.row and torch.equal(d.vector,self.owner.w_ca3_attractors[row]),'exact current row resolution')
                score=float(d.receipt.score)
                # Source-selected anchor ≠ actual input-native apical resonance.
                # Test the original observed q itself against only that row.
                transformed_row,transformed_res,_=lease.resolve_transformed(self.owner,d.vector,q,d.receipt)
                trace=lease.apical_context(self.owner,d.vector,q,d.receipt)
                trace_status=trace['trace_status'];trace_cue_count=len(trace['trace'])
                req(trace_status=='no_authority' and trace_cue_count==0,'source-only bank cannot provide native episode trace')
            else:
                row=d.telemetry.get('row');res=float(d.telemetry.get('resonance',0.))
                score=None;reason=d.reason
            result=dict(authority=d.authority,row=row,score=score,resonance=res,reason=reason,actual_input_transformed_row=transformed_row,actual_input_transformed_resonance=transformed_res,trace_status=trace_status,trace_cue_count=trace_cue_count,execution_permitted=d.execution_permitted)
        req(not result['execution_permitted'] and self.snapshot()==before,'source-only candidate read mutation/grant')
        return result
