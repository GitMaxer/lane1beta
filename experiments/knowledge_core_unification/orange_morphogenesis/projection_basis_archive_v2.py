"""M387 opt-in cold basis envelope preserving FIT content identity.
The v1 geometry and owner digest remain byte-exact. The outer envelope binds
the content map to the inner archive digest, with independently supplied FIT
source *and* content pins required at restore. No raw text, no claim of
semantic deduplication or external source authentication. A legacy v1 archive
can be upgraded only by independently providing every original FIT packet.
"""
from hashlib import sha256
import json
from types import MappingProxyType
from .projection_basis_archive import seal as seal_v1, restore as restore_v1
from .observed_projection_basis import ObservedProjectionBasis
from .corpus_context_bank import Packet,PackedPacket,packet_content_pin
from .typed_source_journal import canonical

_VERSION='orange.observed-bipolar-basis.content-envelope.v2'
_MAX=64*1024*1024

def _hex(p):
    return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)

def _validate_content(content,sources):
    if type(content)is not dict or set(content)!=set(sources) or not content or any(not _hex(p)for p in content.values())or len(set(content.values()))!=len(content):
        raise ValueError('complete independent FIT content identity required')
    return dict(content)

def fit_content_pins(packets,*,expected_fit_pins):
    """Derive name-independent pins from externally verified original packets."""
    if type(expected_fit_pins)is not dict or not expected_fit_pins:raise ValueError('trusted FIT inventory required')
    content={}
    for packet in packets:
        if type(packet)not in (Packet,PackedPacket) or packet.source in content or expected_fit_pins.get(packet.source)!=packet.pin:
            raise ValueError('exact original FIT source packet required')
        content[packet.source]=packet_content_pin(packet)
    return _validate_content(content,expected_fit_pins)

def seal(basis,*,expected_owner):
    if type(basis)is not ObservedProjectionBasis:raise ValueError('observed basis owner')
    with basis._lock:
        if basis.pin()!=expected_owner or not hasattr(basis,'_source_content'):raise ValueError('current basis with complete FIT content required')
        content=_validate_content(dict(basis._source_content),basis._sources)
        inner,ih=seal_v1(basis,expected_owner=expected_owner)
        header=canonical(dict(version=_VERSION,inner_pin=ih,owner=expected_owner,content_pins=[list(x)for x in sorted(content.items())]))
        blob=len(header).to_bytes(4,'little')+header+inner
        if len(blob)>_MAX:raise ValueError('bounded content envelope')
        return blob,sha256(blob).hexdigest()

def restore(blob,*,expected_archive,expected_owner,expected_prior,expected_fit_pins,expected_fit_content):
    if type(blob)is not bytes or not 4<len(blob)<=_MAX or not _hex(expected_archive)or sha256(blob).hexdigest()!=expected_archive or not _hex(expected_owner):raise ValueError('trusted current content envelope')
    n=int.from_bytes(blob[:4],'little')
    if not 0<n<len(blob)-4:raise ValueError('bounded content header')
    raw=blob[4:4+n]
    try:d=json.loads(raw)
    except (UnicodeError,json.JSONDecodeError) as e:raise ValueError('invalid content record')from e
    if type(d)is not dict or set(d)!={'version','inner_pin','owner','content_pins'}or canonical(d)!=raw or d['version']!=_VERSION or d['owner']!=expected_owner or not _hex(d['inner_pin']):raise ValueError('canonical content envelope')
    rows=d['content_pins']
    if type(rows)is not list or any(type(x)is not list or len(x)!=2 or type(x[0])is not str or not x[0]or not _hex(x[1])for x in rows):raise ValueError('canonical content identities')
    content=dict(rows)
    if type(expected_fit_pins)is not dict or rows!=[list(x)for x in sorted(content.items())]or _validate_content(content,expected_fit_pins)!=_validate_content(expected_fit_content,expected_fit_pins):raise ValueError('independent current content inventory differs')
    owner=restore_v1(blob[4+n:],expected_archive=d['inner_pin'],expected_owner=expected_owner,expected_prior=expected_prior,expected_fit_pins=expected_fit_pins)
    owner._source_content=MappingProxyType(content)
    return owner

def upgrade_v1(blob,*,expected_archive,expected_owner,expected_prior,expected_fit_pins,original_fit_packets):
    """Explicit migration, never invent missing legacy content receipts."""
    owner=restore_v1(blob,expected_archive=expected_archive,expected_owner=expected_owner,expected_prior=expected_prior,expected_fit_pins=expected_fit_pins)
    owner._source_content=MappingProxyType(fit_content_pins(original_fit_packets,expected_fit_pins=expected_fit_pins))
    return seal(owner,expected_owner=expected_owner)
