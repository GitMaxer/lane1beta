"""Research-only exclusive native teacher issuance and owner-bound row revision.

This is a caller-attested in-process provenance boundary, not a cryptographic
signature or proof against arbitrary Python/raw-storage mutation. A native
owner session admits only independently observed source receipts it issued.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .native_continual import TrainingCapture,feature_coordinates
from .on_policy_rehearsal import capture_teacher_positions
from .weighted_teacher_ledger import WeightedTeacherLedger,receipt

@dataclass(frozen=True)
class ScopedTeacherReceipt:
    scope:str
    observation_owner_sha256:str
    capture:TrainingCapture
    weights:torch.Tensor
    original_receipt:str
    issue_sha256:str

def issuance_digest(scope,anchor,c,w,d):
    return data_sha256((scope,anchor,vars(c),w,d))

class ScopedTeacherSession:
    def __init__(self,core,run_id,*,ridge=.01):
        if type(run_id) is not str or not run_id:raise ValueError("explicit source session ID")
        self.core=core;self.initial_owner_sha256=data_sha256(core.export_runtime_state());self.run_id=run_id
        self.scope=data_sha256((run_id,self.initial_owner_sha256));self.ridge=ridge
        self.ledger=None
        self.issued={};self.provenance={}
    def _owner(self,core):
        if core is not self.core or self.ledger is not None and feature_coordinates(core.spiking_language_loop)!=self.ledger.coordinates:
            raise ValueError("wrong native observation owner")
    def begin(self,core):
        self._owner(core)
        if self.ledger is not None:raise ValueError("native source coordinate session already initialized")
        loop=core.spiking_language_loop
        self.ledger=WeightedTeacherLedger(tuple(loop.token_ids),feature_coordinates(loop),loop.d_features,ridge=self.ridge)
    @torch.no_grad()
    def capture(self,core,case,*,eos_weight=.25):
        self._owner(core)
        if self.ledger is None:self.begin(core)
        if not 0<eos_weight<=1:raise ValueError("invalid explicit teacher weight")
        anchor=data_sha256(core.export_runtime_state());c,r=capture_teacher_positions(core,case)
        if data_sha256(core.export_runtime_state())!=anchor or not len(c.features):raise ValueError("native source observation did not restore or missing")
        self._owner(core)
        w=torch.where(c.targets==core.eos_token_id,eos_weight,1.).double();d=receipt(c,w);issue=issuance_digest(self.scope,anchor,c,w,d)
        if issue in self.issued or c.case_id in self.provenance:raise ValueError("repeated source issuance")
        z=ScopedTeacherReceipt(self.scope,anchor,c,w,d,issue);self.issued[issue]=z
        self.provenance[c.case_id]=dict(scope=self.scope,observation_owner_sha256=anchor,original_receipt=d,issue_sha256=issue)
        return z,r
    def revise(self,core,add=(),retract=(),*,expected_sha256):
        self._owner(core);rows=[]
        if self.ledger is None:raise ValueError("no native teacher coordinate session")
        for z in add:
            if (type(z) is not ScopedTeacherReceipt or z.scope!=self.scope or self.issued.get(z.issue_sha256) is not z
                or receipt(z.capture,z.weights)!=z.original_receipt or issuance_digest(z.scope,z.observation_owner_sha256,z.capture,z.weights,z.original_receipt)!=z.issue_sha256):
                raise ValueError("unissued or changed native source receipt")
            rows.append((z.capture,z.weights,z.original_receipt))
        for key,d in retract:
            if key not in self.provenance or self.provenance[key]["original_receipt"]!=d:raise ValueError("unissued source retraction")
        return self.ledger.revise(add=tuple(rows),retract=retract,expected_sha256=expected_sha256)
    def resume(self,core,ledger):
        """Resume exact ledger within the same live exclusive source session."""
        self._owner(core)
        if self.ledger is None:raise ValueError("no native teacher coordinate session")
        if type(ledger) is not WeightedTeacherLedger or ledger.vocab!=self.ledger.vocab or ledger.coordinates!=self.ledger.coordinates or ledger.ridge!=self.ledger.ridge:
            raise ValueError("foreign ledger")
        if not ledger.used<=set(self.provenance):raise ValueError("ledger contains unissued sources")
        for key,(digest,x,y,w) in ledger.active.items():
            p=self.provenance[key];z=self.issued[p["issue_sha256"]]
            if digest!=z.original_receipt or not torch.equal(x,z.capture.features) or not torch.equal(y,z.capture.targets) or not torch.equal(w,z.weights):
                raise ValueError("ledger original row differs from issued observation")
        self.ledger=ledger
    def manifest(self):
        return dict(scope=self.scope,initial_owner_sha256=self.initial_owner_sha256,run_id=self.run_id,issuance=self.provenance,manifest_sha256=data_sha256((self.scope,self.provenance)),execution_permitted=False)
