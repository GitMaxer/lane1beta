"""Direct scoped OrientationBank candidate -> role slots, no authority promotion.

Bind exact source receipt, numeric view, bank digest, selected context model
and external sign anchor. The declared text/source/context labels remain
caller attestations; this is not semantic authentication.
"""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.scoped_orientation_bank import (
    OrientationBank,ContextReceipt,input_pin as bank_view_pin
)
from .role_block_bridge import Candidate,from_candidate,input_pin,pin_string
from .block_operator import ROLE_SCHEMA


@dataclass(frozen=True,eq=False)
class ScopedRoleInput:
    status:str
    schema:str
    vector:np.ndarray|None
    agent:int|None
    patient:int|None
    bank_pin:str
    context:str
    source_sha:str
    view_sha:str|None
    model_pin:str|None
    anchor_pin:str|None
    execution_permitted:bool=False

    @property
    def witnessed(self):return None


def route_scoped(bank,receipt,tokens,spans,*,expected_bank_pin,expected_context,
                 expected_source_sha,expected_model_pin=None):
    """Use only the current externally selected immutable bank/context entry."""
    p=pin_string(expected_bank_pin);s=pin_string(expected_source_sha)
    if type(expected_context) is not str or not expected_context:
        raise ValueError('explicit expected source context')
    def refuse(status,view=None,model=None,anchor=None):
        return ScopedRoleInput(status,ROLE_SCHEMA,None,None,None,p,expected_context,s,view,model,anchor)
    if type(bank) is not OrientationBank or bank.digest()!=p:return refuse('foreign_or_stale_bank')
    if type(receipt) is not ContextReceipt or receipt.origin!='observed':return refuse('unqualified_context')
    if receipt.context!=expected_context or receipt.source_sha!=s:return refuse('source_receipt_mismatch')
    try:v=bank_view_pin(tokens,spans)
    except ValueError:return refuse('invalid_source_view')
    if receipt.view_sha!=v:return refuse('source_view_mismatch',v)
    found=[e for e in bank.entries if e.context==expected_context]
    if len(found)!=1:return refuse('context_not_registered',v)
    entry=found[0];m=entry.model.digest();a=entry.model.anchor_pin
    if expected_model_pin is None or pin_string(expected_model_pin)!=m:
        return refuse('context_model_mismatch',v,m,a)
    raw=bank.predict(receipt,tokens,spans)
    if (raw.get('authority')!='candidate_only' or
            raw.get('context_authority')!='declared_source_context_only'):
        return refuse('unqualified_candidate',v,m,a)
    if raw.get('status')!='candidate':return refuse('orientation_uncertain',v,m,a)
    if (raw.get('context'),raw.get('model_pin'),raw.get('context_model_pin'),raw.get('anchor_pin'))!=(expected_context,m,m,a):
        return refuse('orientation_pin_mismatch',v,m,a)
    # The bank just evaluated the exact bound observed view in this call.
    # Bridge to the separately versioned semantic role-slot schema.
    try:
        witness=Candidate('accepted',m,a,input_pin(tokens,spans),
                          raw.get('agent_index'),raw.get('patient_index'),
                          raw.get('orientation_margin'),raw.get('context_distance'))
        q=from_candidate(tokens,spans,witness,producer_pin=m,anchor_pin=a)
    except (TypeError,ValueError):
        return refuse('invalid_role_view',v,m,a)
    return ScopedRoleInput(q.status,q.schema,q.vector,q.agent,q.patient,p,
                           expected_context,s,v,m,a)
