"""Detached private-snapshot codec research; not a checkpoint format.

Finite, local, immutable packets are made from actual transient CPU FP32
tensor bytes. No external/untrusted file is admitted. Integrity is SHA256
against the packet metadata, not authentication. Optional C libraries remain
outside the native dependency set. Decode is bounded by caller-owned geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import zlib

MAX_RAW = 8 * 1024 * 1024
MAX_STORED = MAX_RAW + 1024 * 1024
CODECS = ("zlib1", "raw", "lz4", "zstd", "blosc2-shuffle", "blosc2-bitshuffle")


def codec_available(codec):
    try:
        if codec == "lz4":
            import lz4.frame
        elif codec == "zstd":
            import zstandard
        elif codec.startswith("blosc2-"):
            import blosc2
        return codec in CODECS
    except ImportError:
        return False


def _trusted_size(size):
    if type(size) is not int or not 4 <= size <= MAX_RAW or size % 4:
        raise ValueError("outside trusted FP32 tensor byte geometry")
    return size


def shape_nbytes(shape):
    if (type(shape) is not tuple or not shape or len(shape) > 8
            or any(type(d) is not int or d <= 0 for d in shape)):
        raise ValueError("invalid private tensor shape")
    return _trusted_size(math.prod(shape) * 4)


@dataclass(frozen=True)
class Packet:
    codec: str
    logical_nbytes: int
    payload: bytes
    raw_sha256: bytes
    stored_sha256: bytes


def encode(codec, data):
    if codec not in CODECS:
        raise ValueError("unknown codec")
    raw = memoryview(data).cast("B")
    size = _trusted_size(raw.nbytes)
    if codec == "raw":
        payload = bytes(raw)
    elif codec == "zlib1":
        payload = zlib.compress(raw, 1)
    elif codec == "lz4":
        import lz4.frame
        payload = lz4.frame.compress(raw, compression_level=0, store_size=True,
                                     block_checksum=True, content_checksum=True)
    elif codec == "zstd":
        import zstandard as zstd
        payload = zstd.ZstdCompressor(level=1, write_checksum=True,
                                      write_content_size=True, threads=0).compress(raw)
    else:
        import blosc2 as b
        filt = b.Filter.SHUFFLE if codec == "blosc2-shuffle" else b.Filter.BITSHUFFLE
        payload = b.compress2(raw, codec=b.Codec.LZ4, clevel=1, typesize=4,
                              filters=[b.Filter.NOFILTER]*5+[filt], nthreads=1)
    if type(payload) is not bytes or not 0 < len(payload) <= min(MAX_STORED, size + 1024*1024):
        raise ValueError("invalid bounded stored payload")
    return Packet(codec, size, payload, hashlib.sha256(raw).digest(),
                  hashlib.sha256(payload).digest())


def decode(packet, expected_size):
    """Return disposable mutable bytes, never allocate by advertised size.

    The caller provides expected_size from the known original shape. Reject
    mismatched geometry, truncation/trailing data, and corruption; bound output.
    This is not a sandbox for malicious native-library inputs with forged
    metadata. It is an experiment on in-process, self-produced snapshots.
    """
    size = _trusted_size(expected_size)
    if (type(packet) is not Packet or packet.codec not in CODECS
            or type(packet.logical_nbytes) is not int or packet.logical_nbytes != size
            or type(packet.payload) is not bytes
            or not 0 < len(packet.payload) <= min(MAX_STORED, size + 1024*1024)
            or type(packet.raw_sha256) is not bytes or len(packet.raw_sha256) != 32
            or type(packet.stored_sha256) is not bytes or len(packet.stored_sha256) != 32
            or hashlib.sha256(packet.payload).digest() != packet.stored_sha256):
        raise ValueError("private packet geometry or stored integrity mismatch")
    codec, payload = packet.codec, packet.payload
    try:
        if codec == "raw":
            if len(payload) != size:
                raise ValueError("raw length mismatch")
            raw = bytearray(payload)
        elif codec == "zlib1":
            d = zlib.decompressobj()
            out = d.decompress(payload, size+1)
            if len(out) != size or not d.eof or d.unused_data or d.unconsumed_tail:
                raise ValueError("zlib bounded frame mismatch")
            raw = bytearray(out)
        elif codec == "lz4":
            import lz4.frame as f
            header = f.get_frame_info(payload)
            if (header["content_size"] != size or header["skippable"]
                    or not header["content_checksum"] or not header["block_checksum"]
                    or header["block_size"] > MAX_RAW):
                raise ValueError("lz4 bounded frame header mismatch")
            d = f.LZ4FrameDecompressor()
            out = d.decompress(payload, max_length=size+1)
            if len(out) != size or not d.eof or d.unused_data:
                raise ValueError("lz4 frame length mismatch")
            raw = bytearray(out)
        elif codec == "zstd":
            import zstandard as z
            header = z.get_frame_parameters(payload)
            if (header.content_size != size or header.window_size > MAX_RAW
                    or not header.has_checksum or header.dict_id != 0):
                raise ValueError("zstd bounded frame header mismatch")
            out = z.ZstdDecompressor(max_window_size=MAX_RAW).decompress(
                payload, max_output_size=size, allow_extra_data=False)
            if len(out) != size:
                raise ValueError("zstd length mismatch")
            raw = bytearray(out)
        else:
            import blosc2 as b
            # Validate header sizes against independent expected geometry
            # before calling C decompressor with a fixed disposable dst.
            if len(payload) < 32:
                raise ValueError("short blosc2 chunk")
            nbytes, cbytes, blocksize = b.get_cbuffer_sizes(payload)
            if nbytes != size or cbytes != len(payload) or not 0 < blocksize <= size:
                raise ValueError("blosc2 geometry mismatch")
            raw = bytearray(size)
            if b.decompress2(payload, dst=raw, nthreads=1) is not None:
                raise ValueError("unexpected blosc2 destination mode")
    except Exception as exc:
        raise ValueError("private codec decode rejected") from exc
    if len(raw) != size or hashlib.sha256(raw).digest() != packet.raw_sha256:
        raise ValueError("decoded bytes or raw integrity mismatch")
    return raw
