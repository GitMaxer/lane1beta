"""Detached actual native CA3 writer+cleanup using a single context gate."""
from __future__ import annotations
from dataclasses import dataclass
import os
import threading
import weakref
import numpy as np
import torch

from address import Address, AddressAuthority, Request
from pilot_scope import _NATIVE_IMPRINT, capture_bank
from pole_witness import vector, sim, THRESHOLD, BOUNDARY
from writer import Bank, ReadoutMath

FIELDS = ("w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience", "sdr_column_usage")


@dataclass(frozen=True)
class Entry:
    address: Address
    request: Request
    proof: tuple
    input_proof: tuple = ()


@dataclass(frozen=True, eq=False)
class Stage:
    status: str
    row: int
    request: Request
    proof: tuple
    bank: Bank
    entries: tuple
    parent_generation: int
    prior_digest: str
    result_digest: str
    epoch: tuple
    lease: object
    execution_permitted: bool = False
    input_proof: tuple = ()


@dataclass(frozen=True)
class Selection:
    status: str
    row: int | None
    eligible: tuple
    resonance: float | None = None
    execution_permitted: bool = False


class ContextBank:
    """Disposable single-thread component; never installs into a live Flat.

    Source-only native imprint uses explicit bytes as controlled SDR IDs,
    not a language tokenizer, teacher response or output ID. Both write and
    read always use exactly the same qualified eligibility calculation.
    """

    def __init__(self, owner, authority: AddressAuthority, capacity=4096):
        if type(authority) is not AddressAuthority or type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("bounded context bank")
        bank = capture_bank(owner)
        if len(bank.w_ca3_attractors) or not bool((bank.sdr_column_usage > 0).all()):
            raise ValueError("fresh actual native bank with positive usage required")
        self._owner = weakref.ref(owner)
        self._owner_bank_pin = bank.digest()
        self._pid = os.getpid()
        self._tid = threading.get_ident()
        self._lease = object()
        self._active = True
        self._authority = authority
        self._capacity = capacity
        self._state = (0, bank, ())

    def close(self):
        self._active = False

    def _check(self, owner):
        if (not self._active or self._owner() is not owner or self._pid != os.getpid()
                or self._tid != threading.get_ident()):
            raise ValueError("expired or foreign context owner")
        if capture_bank(owner).digest() != self._owner_bank_pin:
            raise ValueError("detached receiver native bank changed")

    def snapshot(self, owner):
        self._check(owner)
        generation, bank, entries = self._state
        return generation, bank.clone(), entries

    def _eligible(self, req, entries):
        q = self._authority.qualify(req)
        if q.status != "observed":
            return q, ()
        eligible = []
        for i, entry in enumerate(entries):
            if entry.address != q.address:
                continue
            now = self._authority.qualify(entry.request)
            if (now.status == "observed" and now.address == entry.address
                    and set(entry.proof) <= set(now.proof)
                    and set(entry.input_proof) <= set(now.input_proof)):
                eligible.append(i)
        return q, tuple(eligible)

    def eligible(self, owner, req):
        self._check(owner)
        q, rows = self._eligible(req, self._state[2])
        return q.status, rows

    def _epoch(self, req):
        return (self._authority.core.epochs.get(req.scope, 0), self._authority.input_epoch)

    @torch.no_grad()
    def stage(self, owner, req, q, *, f_mod=1.0, inject_failure=False):
        self._check(owner)
        x = vector(q)
        gen, bank, entries = self._state
        qual, eligible = self._eligible(req, entries)
        if qual.status != "observed":
            return None
        if type(f_mod) not in (int, float) or not np.isfinite(f_mod) or not 0 <= f_mod <= 10:
            raise ValueError("invalid native modulation")
        epoch = self._epoch(req)
        old = bank.digest()
        values = [(sim(bank.w_ca3_attractors[i].numpy(), x), i) for i in eligible]
        if values:
            score, row = max(values, key=lambda v: (v[0], -v[1]))
            if abs(score-THRESHOLD) <= BOUNDARY:
                return None
        else:
            score, row = -1., None
        status = "MERGE" if score > THRESHOLD + BOUNDARY else "APPEND"
        if status == "APPEND":
            if len(entries) >= self._capacity:
                return None
            row = len(entries)
        sub = bank.clone([] if status == "APPEND" else [row])
        native_index = _NATIVE_IMPRINT(sub, torch.from_numpy(x.copy()), list(self._authority.native_ids(req)), [], float(f_mod))
        if native_index != 0 or len(sub.w_ca3_attractors) != 1:
            return None  # native numeric boundary disagreement; do not force
        if inject_failure:
            raise RuntimeError("after-native staged failure")
        out = bank.clone()
        for field in FIELDS[:-1]:
            if status == "APPEND":
                setattr(out, field, torch.cat([getattr(out, field), getattr(sub, field)], 0))
            else:
                getattr(out, field)[row].copy_(getattr(sub, field)[0])
        out.sdr_column_usage = sub.sdr_column_usage.clone()
        next_entries = entries + (Entry(qual.address, req, qual.proof, qual.input_proof),) if status == "APPEND" else entries
        if (old != bank.digest() or epoch != self._epoch(req)
                or qual != self._authority.qualify(req)):
            raise ValueError("source or bank changed during stage")
        return Stage(status, row, req, qual.proof, out, next_entries, gen,
                     old, out.digest(), epoch, self._lease,input_proof=qual.input_proof)

    def commit(self, owner, stage):
        """One detached generation publish; rejects stale/mutated staging."""
        self._check(owner)
        gen, old, entries = self._state
        if (type(stage) is not Stage or stage.lease is not self._lease
                or stage.parent_generation != gen or old.digest() != stage.prior_digest
                or stage.bank.digest() != stage.result_digest or self._epoch(stage.request) != stage.epoch):
            raise ValueError("stale or changed stage")
        qual, eligible = self._eligible(stage.request, entries)
        if qual.status != "observed" or qual.proof != stage.proof or qual.input_proof != stage.input_proof:
            raise ValueError("current evidence changed")
        if stage.status == "APPEND":
            if (stage.row != len(entries) or len(stage.entries) != len(entries)+1
                    or stage.entries[:-1] != entries
                    or stage.entries[-1] != Entry(qual.address, stage.request, qual.proof,qual.input_proof)):
                raise ValueError("invalid staged append")
        elif stage.status == "MERGE":
            if stage.row not in eligible or stage.entries != entries:
                raise ValueError("invalid staged merge")
        else:
            raise ValueError("invalid stage status")
        # A Stage object is not a capability: re-execute exact supplied
        # operation would need source modulation/state pins. Here incoming
        # Stage must be the exact object issued by this bank (see _issued).
        if getattr(self, "_issued", None) is not stage:
            raise ValueError("unissued stage")
        self._state = (gen+1, stage.bank.clone(), stage.entries)
        self._issued = None
        return stage.row

    def prepare(self, owner, req, q, **kwargs):
        self._check(owner)
        self._issued = None
        stage = self.stage(owner, req, q, **kwargs)
        self._issued = stage
        return stage

    @torch.no_grad()
    def read(self, owner, req, q):
        self._check(owner)
        x = vector(q)
        gen, bank, entries = self._state
        before = bank.digest()
        qual, eligible = self._eligible(req, entries)
        if not eligible:
            return Selection(qual.status if qual.status != "observed" else "no_current_pole", None, ())
        sub = bank.clone(list(eligible))
        ids = list(self._authority.native_ids(req))
        sdr = sub._compute_cortical_sdr2048(ids, normalize=True)
        _, _ = ReadoutMath.clean_up_stimulus_in_ca3_attractor(
            sub, torch.from_numpy(x.copy()), sdr
        )
        i = sub.last_top_pole_idx
        if self._authority.qualify(req) != qual or before != bank.digest() or self._state[0] != gen:
            raise ValueError("source or bank changed during read")
        if i < 0:
            return Selection("native_no_match", None, eligible)
        return Selection("selected", eligible[i], eligible, sub.last_top_pole_resonance)
