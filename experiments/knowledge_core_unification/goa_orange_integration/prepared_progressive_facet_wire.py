"""Opt-in G72 implementation using one actual source frame serialization.

Preserves exact G70/G72 bytes and dataclasses. All preparation is call
local, no cached owner/source authority or caller-provided metadata.
The caller serializes the explicitly supplied owner against writers.
"""
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import Receipt
from .current_facet_scope import _CurrentFacetScope
from .role_refinement import _field
from .quantized_facet_wire import (
    PrecisionReceipt, _scope_sha, encode_precision, decode_precision, receipt_metadata,
)
from .progressive_facet_wire import ProgressiveReceipt, _levels


def issue_prepared_progressive_receipt(body, *, namespace, spec, request, levels):
    levels = _levels(levels, len(spec.labels))
    scope = _CurrentFacetScope(body, namespace, spec, (), (request,), 1)
    if scope.status != 'ready':
        return None

    # Exactly the source packet admitted by the same scope preflight;
    # caller cannot provide a precomputed field, Frame, or source metadata.
    packet = scope.packets[request]
    rc = Receipt(packet, body.read(packet))
    frame_wire = rc.frame.wire()
    packet_sha = rc.key
    frame_sha = sha256(frame_wire).hexdigest()
    source_bytes = len(packet) + len(frame_wire)
    # _field performs the same actual source/anchor/identity/facet checks.
    # The optional metadata is derived only from this exact fresh Frame.
    point, why, proof = _field(
        rc.frame, rc, request, spec.labels, spec.key,
        (packet_sha, frame_sha, len(frame_wire), rc.roles),
    )
    if why is not None or ((levels[-1] > 0) & ~np.isfinite(point).all(-1)).any():
        return None

    # Everything below is geometry or canonical receipt construction
    # from the single actual verified field, with no persistent state.
    sh = _scope_sha(namespace, spec)
    binding_fields = dict(version='goa.precision-current.v1', scope=sh, query=packet_sha,
                          anchor=request.anchor, identity=request.identity, frame=frame_sha)
    receipts = []
    for k in levels:
        wire = encode_precision(point, k)
        env, _ = decode_precision(wire)
        bind = sha256(encode(dict(binding_fields, wire=wire.hex()))).hexdigest()
        receipts.append(PrecisionReceipt(
            namespace, sh, packet_sha, request.anchor, request.identity, wire, proof,
            bind, env.logical_bits, len(wire), 1, source_bytes,
        ))
    receipts = tuple(receipts)
    s = proof
    meta = encode(dict(version='goa.progressive-current.v1', namespace=namespace,
                       scope=sh, query=packet_sha, anchor=request.anchor,
                       identity=request.identity,
                       source=dict(block=s.block, status=s.status, frame=s.frame_sha,
                                   pins=s.pins, role=s.role),
                       bindings=tuple(r.binding_sha for r in receipts)))
    if len(meta) > 128 << 10:
        raise ValueError('progressive metadata cap')
    payload = b''.join(len(r.precision).to_bytes(2, 'big') + r.precision for r in receipts)
    wire = b'GQS1' + len(meta).to_bytes(4, 'big') + bytes([len(receipts)]) + meta + payload
    # All G70 metadata fields except binding are identical, and each
    # binding has exactly 64 lowercase ASCII hex bytes in canonical JSON.
    # Hence every individual receipt has the same metadata byte length.
    single_meta_size = len(receipt_metadata(receipts[0]))
    if single_meta_size > 128 << 10:
        raise ValueError('receipt metadata cap')
    coordinate_bytes = sum(r.coordinate_wire_bytes for r in receipts)
    repeated_bytes = len(receipts) * (8 + single_meta_size) + coordinate_bytes
    return ProgressiveReceipt(receipts, wire, 1, source_bytes, coordinate_bytes, repeated_bytes)


def verify_prepared_progressive_receipt(body, *, namespace, spec, request, wire):
    """Same bounded GQS1 parse and reissue; metadata is never trusted."""
    if type(wire) is not bytes or not 16 <= len(wire) <= (128 << 10) + 16 * 230 + 9 or wire[:4] != b'GQS1':
        raise ValueError('bounded progressive receipt wire')
    n = int.from_bytes(wire[4:8], 'big')
    count, end = wire[8], 9 + n
    if not 1 <= n <= 128 << 10 or not 1 <= count <= 16 or end >= len(wire):
        raise ValueError('bounded transcript metadata')
    levels, envelopes = [], []
    for _ in range(count):
        if end + 2 > len(wire):
            raise ValueError('short transcript prefix length')
        size = int.from_bytes(wire[end:end + 2], 'big')
        end += 2
        if not 5 <= size <= 228 or end + size > len(wire):
            raise ValueError('bounded transcript prefix')
        env, k = decode_precision(wire[end:end + size])
        end += size
        levels.append(k)
        envelopes.append(env)
    if end != len(wire):
        raise ValueError('trailing transcript bytes')
    _levels(tuple(levels), len(spec.labels))
    current = issue_prepared_progressive_receipt(body, namespace=namespace, spec=spec,
                                                 request=request, levels=tuple(levels))
    if current is None or current.wire != wire:
        return None
    return tuple(envelopes), current
