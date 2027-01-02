"""Exact optional canonical GraphView UTF-8 serialized byte admission.

This limits the existing canonical view representation accepted for hashing,
NOT result envelope bytes, Map/query memory, latency, scalar work or ATP. No
partial digest or byte receipt on refusal; no aggregate text/bytes/fallback.
Caller retains current-view and epistemic verification responsibilities.
"""
from dataclasses import dataclass
from hashlib import sha256

MAX_SERIALIZED_VIEW_BYTES=64*1024*1024
# Conservative smaller fixed encoder-chunk policy used for admission to bound
# generation overshoot. This is not a speed promotion of buffered research.
CHUNK_BYTES=16384
CHUNK_ROWS=32


def validate_serialized_view_byte_limit(limit):
    if type(limit) is not int or not 0<=limit<=MAX_SERIALIZED_VIEW_BYTES:
        raise ValueError('explicit canonical UTF-8 byte limit out of range')
    return limit


class SerializedViewByteLimitExceeded(ValueError):
    """No canonical view digest or exact complete byte receipt was issued."""


@dataclass(frozen=True)
class DigestByteReceipt:
    digest:str
    serialized_bytes:int
    max_serialized_bytes:int
    def __post_init__(self):
        validate_serialized_view_byte_limit(self.max_serialized_bytes)
        if (type(self.digest) is not str or len(self.digest)!=64 or any(c not in '0123456789abcdef' for c in self.digest) or
                type(self.serialized_bytes) is not int or not 1<=self.serialized_bytes<=self.max_serialized_bytes):
            raise ValueError('invalid complete canonical byte receipt')


def bounded_view_digest(view,*,max_serialized_bytes:int)->DigestByteReceipt:
    """Hash canonical bytes only while exact total fits; otherwise refuse.

    Encoder emits bounded chunks by the verified typed GraphView serializer.
    On an over-limit chunk, reject before hashing it; at most that chunk was
    generated beyond accepted bytes. No exact total known on refusal, so none
    returned. Complete successful receipt includes exact UTF-8 byte length.
    This is not a hard cap on intermediate Python memory or prior graph work.
    """
    cap=validate_serialized_view_byte_limit(max_serialized_bytes)
    from .view_digest_buffered import canonical_buffered_chunks
    h=sha256();count=0
    for chunk in canonical_buffered_chunks(view,max_batch_bytes=CHUNK_BYTES,max_batch_rows=CHUNK_ROWS):
        if type(chunk) is bytes:size=len(chunk)
        elif (type(chunk) is memoryview and chunk.ndim==1 and chunk.itemsize==1
                and chunk.c_contiguous and chunk.readonly):size=chunk.nbytes
        else:raise TypeError('noncanonical byte chunk shape')
        if size>cap-count:
            raise SerializedViewByteLimitExceeded('canonical view serialized UTF-8 byte limit exceeded')
        h.update(chunk);count+=size
    return DigestByteReceipt(h.hexdigest(),count,cap)
