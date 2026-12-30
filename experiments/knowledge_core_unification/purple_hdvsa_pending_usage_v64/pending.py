"""Experimental two-phase source-only stage preserving current committed CA3 read views.
Native Bank only. Trusted enrolled source fixture; no Flat/default or W/clock.
"""
from dataclasses import dataclass
import torch
from pilot_scope import capture_bank
from registration import FIELDS,Entry,row_sha,tsha,req

@dataclass(frozen=True,eq=False)
class Pending:
    packet:object
    stage:object
    prior_snapshot:tuple
    delta:torch.Tensor
    delta_sha:str

class Registrar:
    def __init__(self,session):
        self.session=session;self._pending=None
    def begin(self,owner,p):
        s=self.session;s._validate(owner,p)
        req(self._pending is None,'one pending occurrence')
        req(p.scope_key not in s._entries and not any(e.packet.receipt.scope==p.receipt.scope for e in s._entries.values()),'no pending merge or repeated event')
        before=s.snapshot();q=s.anchor(p);bank=capture_bank(owner)
        stage=s.scope.stage(owner,bank,s.rows,p.receipt,q.numpy(),p.selected_ids,[],1.)
        req(stage is not None and stage.status=='APPEND' and not stage.execution_permitted,'actual source-only pending APPEND')
        s.scope.validate_stage(owner,capture_bank(owner),s.rows,stage)
        delta=stage.bank.sdr_column_usage-owner.sdr_column_usage
        # Native writer computes selected source SDR, no response IDs and +.25 each used column.
        expected=(stage.bank.w_ca3_sdr[stage.row]>0).float()*.25
        req(torch.equal(delta,expected),'unaccounted usage delta')
        req(s.snapshot()==before,'private stage changed committed bank')
        pnd=Pending(p,stage,before,delta.clone(),tsha(delta));self._pending=pnd
        return pnd
    def _check(self,owner,pnd):
        s=self.session
        req(type(pnd) is Pending and pnd is self._pending,'current exact pending stage object')
        s._validate(owner,pnd.packet)
        req(s.snapshot()==pnd.prior_snapshot,'committed owner or registry changed since stage')
        s.scope.validate_stage(owner,capture_bank(owner),s.rows,pnd.stage)
        delta=pnd.stage.bank.sdr_column_usage-owner.sdr_column_usage
        req(tsha(delta)==pnd.delta_sha and torch.equal(delta,pnd.delta),'staged usage ledger changed')
    def cancel(self,owner,pnd):
        self._check(owner,pnd);self._pending=None
    def commit(self,owner,pnd,*,authorize=False,inject_failure=False):
        self._check(owner,pnd);req(authorize is True,'explicit disposable fixture commit required')
        s=self.session;stage=pnd.stage;p=pnd.packet;q=s.anchor(p)
        req(torch.equal(stage.bank.w_ca3_attractors[stage.row],q),'stage anchor')
        before=s.snapshot();rows=s.rows;entries=s._entries;fields={k:getattr(owner,k) for k in FIELDS}
        e=Entry(p,stage.row,row_sha(stage.bank,stage.row),tsha(q))
        try:
            for k in FIELDS:setattr(owner,k,getattr(stage.bank,k).detach().clone())
            if inject_failure:raise ValueError('injected failure after field assignments')
            s.rows=stage.rows;s._entries={**entries,p.scope_key:e}
            req(owner.digest()==stage.result_digest and s.registry.current(p.receipt),'actual source commit parity')
            req(torch.equal(owner.sdr_column_usage-fields['sdr_column_usage'],pnd.delta),'exact pending usage consumed once')
            for j in range(len(rows)):
                req(row_sha(owner,j)==entries[(rows[j].receipt.scope,rows[j].receipt.occurrence_id)].row_sha,'old physical row overwritten')
        except BaseException:
            for k,v in fields.items():setattr(owner,k,v)
            s.rows=rows;s._entries=entries
            assert s.snapshot()==before
            self._pending=None
            raise
        self._pending=None
        return e
    def discard_stale(self):
        # Only private pending object; does not change owner or commit new data.
        self._pending=None
