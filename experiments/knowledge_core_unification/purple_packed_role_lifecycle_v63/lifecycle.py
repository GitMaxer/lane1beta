"""P63: exact packed role-frame component; not a runtime/authority system.

No learned answers are cached. Every cleanup compares all 4 existing, supplied
role codes, in native order. Source tickets are external reference fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
from typing import Mapping

import numpy as np
import torch
from ziwago.cognition.language import role_vsa as native

ROLES = tuple(native.ROLE_BLOCK_PERMUTATIONS)
D = native.CODE_DIM
SHAPE = (native.N_BLOCKS, native.BLOCK_WIDTH)
MAX_HEADER = 16_384
MAX_IDS = 256
MAX_EPOCH = 2**63 - 1
MAGIC = b'P63\x01'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def jam(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha_token_ids(x):
    return digest(jam(list(x)))


def valid_digest(x):
    return type(x) is str and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def ids(x, vocab_size):
    require(isinstance(x, (tuple, list)) and 0 < len(x) <= MAX_IDS, 'bounded token list')
    require(all(type(i) is int and 0 <= i < vocab_size for i in x), 'token ID range')
    return tuple(x)


def frame_ids(frame, vocab_size):
    require(isinstance(frame, Mapping) and set(frame) == set(ROLES), 'exact role set')
    return tuple(ids(frame[r], vocab_size) for r in ROLES)


def owner_ok(owner):
    return type(owner) is str and 0 < len(owner) <= 128 and owner.isascii()


def epoch_ok(epoch):
    return type(epoch) is int and 0 <= epoch <= MAX_EPOCH


def native_encode(encoder, span):
    """Exactly the stock BPE union, not position-aware and not an answer lookup."""
    code = torch.stack([encoder.encode_token_id(i).detach().float() for i in span]).amax(dim=0)
    require(tuple(code.shape) == (D,) and code.device.type == 'cpu', 'native CPU code dimensions')
    arr = code.numpy()
    require(np.all((arr == 0) | (arr == 1)), 'native binary code')
    return np.ascontiguousarray(arr, dtype=np.uint8)


class Kernel:
    """Shared, immutable native coordinate map; no per-frame learned state."""
    def __init__(self):
        require(D == 2048 and len(ROLES) == 4, 'fixed native role contract')
        self.operator_sha = native.operator_sha256()
        self.dst = []
        self.sign = []
        # Execute actual native binding to derive each coefficient and inverse
        # map. Input index+1 distinguishes every coordinate even with a sign.
        basis = torch.arange(1, D + 1, dtype=torch.float32)
        for role in ROLES:
            bound = native.bind_role(basis, role).numpy()
            src = np.abs(bound).astype(np.int32) - 1
            require(np.array_equal(np.sort(src), np.arange(D)), 'native bijection')
            dst = np.empty(D, dtype=np.int16)
            dst[src] = np.arange(D, dtype=np.int16)
            sign = np.sign(bound[dst]).astype(np.int8)
            require(np.array_equal(native.unbind_role(torch.from_numpy(bound), role).numpy(), basis.numpy()), 'native inverse')
            dst.setflags(write=False)
            sign.setflags(write=False)
            self.dst.append(dst)
            self.sign.append(sign)
        self.dst = tuple(self.dst)
        self.sign = tuple(self.sign)

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.dst + self.sign)

    def bind_delta(self, bundle, role_i, old, new):
        # XOR support identifies exactly the +/-2 changed coordinates.
        old_bits, new_bits = unpack_binary(old), unpack_binary(new)
        changed = np.flatnonzero(old_bits != new_bits)
        out = np.frombuffer(bundle, dtype=np.int8).copy()
        dst = self.dst[role_i][changed]
        # Work in int16 transiently; reject before any wrapping conversion.
        nxt = out[dst].astype(np.int16) + 2 * self.sign[role_i][changed].astype(np.int16) * (
            new_bits[changed].astype(np.int16) - old_bits[changed].astype(np.int16))
        require(np.all((nxt >= -4) & (nxt <= 4) & ((nxt % 2) == 0)), 'aggregate integer bounds')
        out[dst] = nxt.astype(np.int8)
        return out.tobytes(), len(changed)

    def unbind(self, bundle, role_i):
        # Multiplication in float preserves native signed zero on negative-mask
        # positions; integer multiply followed by float conversion would not.
        a = np.frombuffer(bundle, dtype=np.int8)[self.dst[role_i]].astype(np.float32)
        a *= self.sign[role_i].astype(np.float32)
        return torch.from_numpy(a.reshape(SHAPE))


def pack_binary(code):
    require(code.shape == (D,) and np.all((code == 0) | (code == 1)), 'binary role vector')
    return np.packbits(code.astype(np.uint8), bitorder='little').tobytes()


def unpack_binary(data):
    require(type(data) is bytes and len(data) == D // 8, 'packed slot extent')
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder='little')


def dense_binary(code):
    return code.astype('<f4').tobytes()


def as_dense(data):
    require(type(data) is bytes and len(data) == D * 4, 'FP32 slot extent')
    return torch.from_numpy(np.frombuffer(data, dtype='<f4').copy())


def native_bundle(codes):
    return native.bundle_roles({r: torch.from_numpy(c.astype(np.float32)) for r, c in zip(ROLES, codes)})


def packed_bundle(bundle):
    arr = bundle.detach().numpy().reshape(D)
    require(np.all(np.isin(arr, [-4, -2, 0, 2, 4])), 'aggregate integer lattice')
    return arr.astype(np.int8).tobytes()


def dense_bundle(bundle):
    return bundle.detach().numpy().astype('<f4').tobytes()


def aliases(spans, slots):
    for i, a in enumerate(slots):
        for j in range(i):
            require(spans[i] == spans[j] or a != slots[j], 'distinct source spans share slot code')


@dataclass(frozen=True)
class State:
    owner: str
    epoch: int
    source: tuple
    spans: tuple
    slots: tuple[bytes, ...]
    aggregate: bytes


@dataclass(frozen=True)
class EditTicket:
    owner: str
    epoch: int
    old_pin: str
    new_source_sha: str
    new_frame_sha: str
    role: str


@dataclass(frozen=True)
class RestoreTicket:
    owner: str
    epoch: int
    source_sha: str
    pin: str


@dataclass(frozen=True)
class ReadResult:
    unbound: torch.Tensor
    scores: tuple[int, ...]
    winner: int
    trace: torch.Tensor
    column: torch.Tensor


class RoleFrame:
    """Canonical immutable payload with all-or-none replacement under current pin.

    Experimental single-threaded component. Ticket issuance is *not* authority;
    caller must supply independently authenticated native scope in real use.
    No owner/fact/row/epoch native lifecycle mutation exists in this module.
    """
    def __init__(self, encoder, kernel, mode, owner, source, frame):
        require(mode in ('full', 'delta', 'packed'), 'arm mode')
        require(owner_ok(owner), 'owner')
        self.encoder, self.kernel, self.mode = encoder, kernel, mode
        self._state = self._rebuild(owner, 0, ids(source, encoder.vocab_size), frame_ids(frame, encoder.vocab_size))

    @property
    def fmt(self):
        return 'packed' if self.mode == 'packed' else 'dense'

    def _slot(self, code):
        return pack_binary(code) if self.fmt == 'packed' else dense_binary(code)

    def _agg(self, b):
        return packed_bundle(b) if self.fmt == 'packed' else dense_bundle(b)

    def _rebuild(self, owner, epoch, source, spans):
        codes = tuple(native_encode(self.encoder, span) for span in spans)
        slots = tuple(self._slot(c) for c in codes)
        aliases(spans, slots)
        return State(owner, epoch, source, spans, slots, self._agg(native_bundle(codes)))

    @property
    def owner(self):
        return self._state.owner

    @property
    def epoch(self):
        return self._state.epoch

    def tensor_payload_bytes(self):
        return sum(map(len, self._state.slots)) + len(self._state.aggregate)

    def data(self):
        return self._state.slots, self._state.aggregate

    def bundle(self):
        if self.fmt == 'packed':
            arr = np.frombuffer(self._state.aggregate, dtype=np.int8).astype(np.float32)
            return torch.from_numpy(arr.reshape(SHAPE))
        return as_dense(self._state.aggregate).reshape(SHAPE)

    def _header(self, s):
        return dict(version=1, fmt=self.fmt, operator=self.kernel.operator_sha,
                    owner=s.owner, epoch=s.epoch, source=s.source, spans=s.spans)

    def snapshot(self):
        s = self._state
        header = jam(self._header(s))
        require(len(header) <= MAX_HEADER, 'bounded snapshot header')
        body = MAGIC + struct.pack('>I', len(header)) + header + b''.join(s.slots) + s.aggregate
        return body + hashlib.sha256(body).digest()

    def restore_ticket_fixture(self):
        s = self._state
        return RestoreTicket(s.owner, s.epoch, sha_token_ids(s.source), self.snapshot()[-32:].hex())

    def edit_ticket_fixture(self, role, source, frame):
        # Convenience fixture only — test outside admission; not native scope.
        s = self._state
        return EditTicket(s.owner, s.epoch, self.snapshot()[-32:].hex(),
                          sha_token_ids(ids(source, self.encoder.vocab_size)),
                          digest(jam(frame_ids(frame, self.encoder.vocab_size))), role)

    def edit(self, ticket, source, frame):
        s = self._state
        require(type(ticket) is EditTicket and ticket.owner == s.owner and type(ticket.epoch) is int
                and ticket.epoch == s.epoch, 'current edit owner/epoch')
        require(s.epoch < MAX_EPOCH, 'epoch exhaustion')
        new_source = ids(source, self.encoder.vocab_size)
        spans = frame_ids(frame, self.encoder.vocab_size)
        require(ticket.role in ROLES and ticket.old_pin == self.snapshot()[-32:].hex()
                and ticket.new_source_sha == sha_token_ids(new_source)
                and ticket.new_frame_sha == digest(jam(spans)), 'pinned source/frame/edit role')
        require(new_source != s.source, 'distinct lexical source')
        changed = [i for i in range(len(ROLES)) if spans[i] != s.spans[i]]
        role_i = ROLES.index(ticket.role)
        require(changed == [role_i], 'exactly one authorized facet (no overlap)')
        new_slot = self._slot(native_encode(self.encoder, spans[role_i]))
        require(new_slot != s.slots[role_i], 'distinct source aliases old code')
        slots = tuple(new_slot if i == role_i else v for i, v in enumerate(s.slots))
        aliases(spans, slots)
        if self.mode == 'packed':
            aggregate, n_changed = self.kernel.bind_delta(s.aggregate, role_i, s.slots[role_i], new_slot)
        else:
            old = as_dense(s.slots[role_i])
            new = as_dense(new_slot)
            n_changed = int(torch.count_nonzero(old != new))
            if self.mode == 'full':
                aggregate = dense_bundle(native.bundle_roles({r:as_dense(v) for r,v in zip(ROLES,slots)}))
            else:
                aggregate = dense_bundle(self.bundle() + native.bind_role(2 * (new - old), ticket.role).reshape(SHAPE))
        # Only commit after validation; no mutation on an exception.
        self._state = State(s.owner, s.epoch + 1, new_source, spans, slots, aggregate)
        return n_changed

    def read(self, owner, epoch, role):
        s = self._state
        require(owner == s.owner and type(epoch) is int and epoch == s.epoch and role in ROLES, 'current read owner/epoch/role')
        role_i = ROLES.index(role)
        if self.fmt == 'packed':
            raw = self.kernel.unbind(s.aggregate, role_i)
            w = raw.numpy().reshape(D).astype(np.int16)
            total = int(w.sum(dtype=np.int32))
            supports = [np.flatnonzero(unpack_binary(code)) for code in s.slots]
            scores = tuple(2 * int(w[support].sum(dtype=np.int32)) - total for support in supports)
            winner = scores.index(max(scores))
            selected = torch.from_numpy(unpack_binary(s.slots[winner]).astype(np.float32)).reshape(SHAPE)
        else:
            raw = native.unbind_role(self.bundle(), role)
            candidates = [as_dense(slot).reshape(SHAPE) for slot in s.slots]
            scores = tuple(int(torch.dot(raw.reshape(D), 2 * x.reshape(D) - 1)) for x in candidates)
            winner = scores.index(max(scores))
            selected = candidates[winner]
        trace = native.k_wta_by_block(selected)
        column = native.token_code_to_projector_column(trace, 516)
        return ReadResult(raw, scores, winner, trace, column)

    @classmethod
    def restore(cls, encoder, kernel, mode, data, ticket):
        require(mode in ('full', 'delta', 'packed'), 'restore arm')
        require(type(data) is bytes and len(MAGIC) + 4 + 32 < len(data) <= MAX_HEADER + 41_000 + 40, 'bounded snapshot')
        require(type(ticket) is RestoreTicket and owner_ok(ticket.owner) and epoch_ok(ticket.epoch)
                and valid_digest(ticket.pin) and valid_digest(ticket.source_sha), 'external restore ticket')
        body, receipt = data[:-32], data[-32:]
        require(body.startswith(MAGIC) and hashlib.sha256(body).digest() == receipt
                and receipt.hex() == ticket.pin, 'snapshot pinned digest')
        n = struct.unpack('>I', body[len(MAGIC):len(MAGIC)+4])[0]
        p = len(MAGIC)+4
        require(0 < n <= MAX_HEADER and p+n <= len(body), 'header extent')
        try:
            header = json.loads(body[p:p+n])
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError('invalid snapshot header') from e
        require(type(header) is dict and set(header) == {'version','fmt','operator','owner','epoch','source','spans'}
                and jam(header) == body[p:p+n], 'canonical header')
        fmt = 'packed' if mode == 'packed' else 'dense'
        require(type(header['version']) is int and header['version'] == 1 and header['fmt'] == fmt
                and header['operator'] == kernel.operator_sha and header['owner'] == ticket.owner
                and epoch_ok(header['epoch']) and header['epoch'] == ticket.epoch, 'current source/operator/epoch')
        source = ids(header['source'], encoder.vocab_size)
        require(sha_token_ids(source) == ticket.source_sha, 'restore source')
        require(type(header['spans']) is list and len(header['spans']) == len(ROLES), 'restore span count')
        spans = frame_ids(dict(zip(ROLES, header['spans'])), encoder.vocab_size)
        slot_size = D//8 if fmt == 'packed' else D*4
        aggregate_size = D if fmt == 'packed' else D*4
        payload = body[p+n:]
        require(len(payload) == len(ROLES)*slot_size+aggregate_size, 'exact payload extent')
        # Re-encode claims under the supplied *current* exact encoder: no trust
        # in a merely self-consistent rehashed payload. Aggregate exact rebuild.
        obj = cls.__new__(cls)
        obj.encoder, obj.kernel, obj.mode = encoder, kernel, mode
        obj._state = obj._rebuild(ticket.owner, ticket.epoch, source, spans)
        expected = b''.join(obj._state.slots) + obj._state.aggregate
        require(expected == payload and obj.snapshot() == data, 'payload/source/native parity')
        return obj
