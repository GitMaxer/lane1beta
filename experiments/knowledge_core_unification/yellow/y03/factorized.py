"""Experimental partner-role transport without raw wording residual.
Uses only current observed literal partner span, original source receipt, and
native sensory vectors. Does not grant retrieval, change a row, or fit W.
"""
from __future__ import annotations
import inspect
from pathlib import Path
import torch
from torch.nn import functional as F
import role_source_panel as rp
import transport as tr

PARENT_SHA='7bf48892de01525adb5304162f1186011d359a585536b42b12d3fa2d29c5908d'
PANEL_SHA='500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd'

def req(ok,msg):
    if not ok: raise RuntimeError(msg)

def partner_direction(vectors,partner_role):
    """Fixed original 24D sensory projection. Zero the query/wording block.
    No output labels, external embedding model, or raw query input.
    Recompute from the observed sensory vectors, not rounded mixed residual.
    """
    req(partner_role in rp.ROLES,'invalid explicit partner role')
    req(isinstance(vectors,torch.Tensor)and vectors.dtype==torch.float32 and vectors.device.type=='cpu'and vectors.ndim==2 and vectors.shape[1]==64 and 0<vectors.shape[0]<=32 and bool(torch.isfinite(vectors).all()),'invalid observed partner vectors')
    combined=vectors.sum(dim=0);req(tr.valid(combined),'degenerate observed partner')
    sensory=F.normalize(combined,dim=0)
    basis=torch.from_numpy(rp.role_projection()).to(sensory)
    projected=basis[:,:24].T@sensory
    req(float(projected.norm())>1e-8 and bool(torch.isfinite(projected).all()),'degenerate partner projection')
    value=F.normalize(projected,dim=0);role=rp.ROLES.index(partner_role)
    out=torch.zeros_like(sensory);out[24*role:24*(role+1)]=value
    req(tr.valid(out)and abs(float(out.norm())-1)<2e-6,'invalid role factor')
    return out

class FactorizedTransport(tr.ContextTransport):
    """Reuse exact existing native hook and two-source/lease admission gates.
    Override only the detached residual after the parent capture succeeds.
    A failure is an explicit refusal (no transport), not manufactured evidence.
    """
    def __init__(self,controller,emit):
        req(tr.sha_file(tr.__file__)==PARENT_SHA and tr.sha_file(rp.__file__)==PANEL_SHA,'exact parent and source panel required')
        super().__init__(controller,'context',emit)
    def _capture(self,q,decision):
        before=len(self.captures);super()._capture(q,decision)
        if len(self.captures)==before:return
        req(len(self.captures)==before+1,'unexpected parent capture inventory')
        c=self.controller;old,both,raw=self.captures[-1]
        req(old is decision and both==self._both(),'parent source/decision changed')
        event=c.event;selected=event.selected();partner=next(o for o in event.occurrences if o.role!=selected.role)
        r=c.writer.receipts.get((event.source_id,partner))
        req(r is not None and any(r is b for b in both)and c.writer.registry.current(r)and r.identity==partner.literal and r.role==partner.role,'current independently witnessed partner required')
        spans=rp.span_token_ids(self.core,event,c.prompt_ids,self.decoder);ids=spans[partner]
        vectors=torch.stack([self.core.get_vec64(t).detach().to(q)for t in ids])
        try:factor=partner_direction(vectors,partner.role)
        except RuntimeError as err:
            self.captures.pop();self.emit(dict(stage='factorization_refused',source=event.source_id,reason=str(err),execution_permitted=False));return
        self.captures[-1]=(old,both,factor)
        from fresh_source_alias_capture import tensor
        self.emit(dict(stage='factorization',source=event.source_id,partner=partner.literal,partner_role=partner.role,partner_ids=list(ids),partner_receipt=r.occurrence_id,raw_residual=tensor(raw),partner_vectors=tensor(vectors),factor=tensor(factor),authority_created=False,execution_permitted=False))
