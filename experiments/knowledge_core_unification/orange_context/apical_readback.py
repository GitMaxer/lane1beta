"""Read-only native component trace handoff from the exact selected global row.

No Flat patch, no generic install/restore API and no generation. A disposable
receiver must already contain the exact detached bank. Native readout
threshold, unique trace status, provenance and epoch all gate readback.
"""
from __future__ import annotations
from dataclasses import dataclass
import os,threading,weakref
import torch

from bank import ContextBank
from pilot_scope import capture_bank
from pole_witness import vector
from writer import ReadoutMath
from ziwago.organism.trainer_handoff import data_sha256


@dataclass(frozen=True)
class TraceReceipt:
    status: str
    row: int | None = None
    trace: tuple[int,...] = ()
    resonance: float | None = None
    execution_permitted: bool = False


class ReadbackLease:
    def __init__(self,bank:ContextBank,owner,receiver):
        if type(bank)is not ContextBank or receiver is owner:raise ValueError("distinct disposable receiver required")
        g,b,entries=bank.snapshot(owner)
        if b.digest()!=capture_bank(receiver).digest():raise ValueError("receiver bank does not match scoped bank")
        self._bank=bank;self._owner=weakref.ref(owner);self._receiver=weakref.ref(receiver)
        self._generation=g;self._bank_sha=b.digest();self._receiver_sha=data_sha256(receiver.export_state_dict())
        self._threshold=float(receiver.apical_min_resonance)
        self._pid=os.getpid();self._tid=threading.get_ident();self._closed=False

    def close(self):self._closed=True

    def _check(self):
        o=self._owner();r=self._receiver()
        if self._closed or o is None or r is None or self._pid!=os.getpid()or self._tid!=threading.get_ident():
            raise ValueError("expired readback lease")
        g,b,_=self._bank.snapshot(o)
        if (g!=self._generation or b.digest()!=self._bank_sha or capture_bank(r).digest()!=self._bank_sha
                or data_sha256(r.export_state_dict())!=self._receiver_sha or float(r.apical_min_resonance)!=self._threshold):
            raise ValueError("stale bank, trace or receiver threshold")
        return o,r,b

    @torch.no_grad()
    def read(self,req,q):
        o,r,b=self._check();x=vector(q)
        current=self._bank.read(o,req,x)
        if current.row is None:return TraceReceipt(current.status)
        row=current.row
        # Apply the original resolver threshold on the selected singleton.
        # This is not a second unscoped nearest-neighbour resolution.
        selected=b.clone([row]);selected.apical_min_resonance=self._threshold
        j,resonance=ReadoutMath.resolve_episode_pole(selected,torch.from_numpy(x.copy()))
        if j is None:return TraceReceipt("below_native_apical_threshold",row,resonance=resonance)
        if j!=0:raise ValueError("singleton apical resolver disagreement")
        status=r.episode_trace_status(row);trace=tuple(r.episode_trace(row))
        self._check()
        again=self._bank.read(o,req,x)
        if again!=current:raise ValueError("current source selection changed")
        if status!="unique" or not trace:return TraceReceipt("trace_"+status,row,resonance=resonance)
        return TraceReceipt("unique",row,trace,resonance)
