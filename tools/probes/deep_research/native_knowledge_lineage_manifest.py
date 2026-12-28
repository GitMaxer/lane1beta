"""V590: content-addressed durable generation manifest, independent head pin.

No mutable latest pointer, automatic rollback fallback, archive discovery or
garbage deletion. All referenced archive pins must validate before manifest
publication. A previous manifest remains immutable and explicitly historical.
This is metadata-only and POSIX filesystem publication shares V588 primitives.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,fields
import hashlib
import json
from pathlib import Path

from .native_knowledge_archive import (
    ArchivePin,RestoredHistory,encode_archive,load_archive,
    _canonical,_pairs,_integer,_reject_number,_publish_bytes,_read_bytes,
)
from .native_knowledge_journal import _sha,_clock
from .native_knowledge_lineage import (
    KnowledgeLineage,GenerationLink,StreamAnchor,MAX_GENERATIONS,MAX_LINEAGE_ROWS,_link,
)

SCHEMA="lane.knowledge.lineage.manifest.v1"
MAX_MANIFEST_BYTES=8*1024*1024
MAX_REFERENCED_BYTES=64*1024*1024


@dataclass(frozen=True,slots=True)
class ManifestPin:
    sha256:str
    lineage_head:str
    byte_count:int

    def __post_init__(self):
        if (not _sha(self.sha256) or not _sha(self.lineage_head)
                or type(self.byte_count) is not int or not 1<=self.byte_count<=MAX_MANIFEST_BYTES):
            raise ValueError("manifest invalid independently held pin")


@dataclass(frozen=True,slots=True)
class ManifestIndex:
    genesis:str
    head:str
    transactions:int
    row_count:int
    links:tuple[GenerationLink,...]

    def __post_init__(self):
        if (not _sha(self.genesis) or not _sha(self.head)
                or not _clock(self.transactions) or not _clock(self.row_count)
                or self.row_count>MAX_LINEAGE_ROWS or self.transactions>self.row_count
                or type(self.links) is not tuple or len(self.links)>MAX_GENERATIONS):
            raise ValueError("manifest index bounds")
        if not self.links:
            if (self.head!=self.genesis or self.transactions or self.row_count):
                raise ValueError("manifest nonempty counts without generation")
            return
        prev=self.genesis;last_offset=-1;pins=set();total_bytes=0;total_anchors=0
        for i,k in enumerate(self.links,1):
            if (type(k) is not GenerationLink or type(k.archive_pin) is not ArchivePin
                    or type(k.anchors) is not tuple or not k.anchors
                    or len(k.anchors)>MAX_LINEAGE_ROWS
                    or any(type(a) is not StreamAnchor for a in k.anchors)
                    or not _clock(k.ordinal) or not _clock(k.transaction_offset)
                    or k.ordinal!=i or k.transaction_offset<=last_offset
                    or k.transaction_offset>=self.transactions or (i==1 and k.transaction_offset!=0)
                    or k.archive_pin.sha256 in pins):
                raise ValueError("manifest invalid generation/link inventory")
            total_bytes+=k.archive_pin.byte_count;total_anchors+=len(k.anchors)
            if total_bytes>MAX_REFERENCED_BYTES or total_anchors>MAX_LINEAGE_ROWS:
                raise ValueError("manifest referenced byte/anchor budget")
            streams=tuple((a.key,a.source) for a in k.anchors)
            if tuple(sorted(set(streams)))!=streams:
                raise ValueError("manifest noncanonical source anchors")
            if k!=_link(prev,i,k.transaction_offset,k.archive_pin,k.anchors):
                raise ValueError("manifest generation hash mismatch")
            pins.add(k.archive_pin.sha256);prev=k.head;last_offset=k.transaction_offset
        if prev!=self.head:
            raise ValueError("manifest head mismatch")


def _pin(pin):
    if type(pin) is not ManifestPin:
        raise ValueError("manifest independent expected pin required")


def _exact(value,cls):
    if type(value) is not dict or set(value)!={f.name for f in fields(cls)}:
        raise ValueError("manifest exact "+cls.__name__+" fields required")
    return value


def _index(chain):
    if type(chain) is not KnowledgeLineage:
        raise ValueError("manifest requires qualified lineage")
    return ManifestIndex(chain.genesis,chain.head,chain.transactions,chain.row_count,chain.links)


def encode_manifest(chain,*,expected_head):
    if not _sha(expected_head) or type(chain) is not KnowledgeLineage or chain.head!=expected_head:
        raise ValueError("manifest wrong lineage head")
    index=_index(chain)
    raw=_canonical({"schema":SCHEMA,"index":asdict(index)})
    if len(raw)>MAX_MANIFEST_BYTES:
        raise ValueError("manifest byte budget")
    return raw,ManifestPin(hashlib.sha256(raw).hexdigest(),index.head,len(raw))


def decode_index(raw,*,expected_pin):
    _pin(expected_pin)
    if (type(raw) is not bytes or len(raw)!=expected_pin.byte_count
            or len(raw)>MAX_MANIFEST_BYTES or hashlib.sha256(raw).hexdigest()!=expected_pin.sha256):
        raise ValueError("manifest byte pin mismatch")
    try:
        obj=json.loads(raw.decode("utf-8"),object_pairs_hook=_pairs,parse_int=_integer,
                       parse_float=_reject_number,parse_constant=_reject_number)
        if type(obj) is not dict or set(obj)!={"schema","index"} or obj["schema"]!=SCHEMA:
            raise ValueError("manifest unsupported schema")
        idx=_exact(obj["index"],ManifestIndex)
        if type(idx["links"]) is not list or len(idx["links"])>MAX_GENERATIONS:
            raise ValueError("manifest generation budget")
        links=[];anchors_count=0
        for item in idx["links"]:
            k=_exact(item,GenerationLink)
            pin=ArchivePin(**_exact(k["archive_pin"],ArchivePin))
            if type(k["anchors"]) is not list:
                raise ValueError("manifest anchor schema")
            anchors_count+=len(k["anchors"])
            if anchors_count>MAX_LINEAGE_ROWS:
                raise ValueError("manifest anchor budget")
            anchors=[]
            for item2 in k["anchors"]:
                a=_exact(item2,StreamAnchor)
                if type(a["key"]) is not list or len(a["key"])!=3:
                    raise ValueError("manifest directed key schema")
                anchors.append(StreamAnchor(**{**a,"key":tuple(a["key"])}))
            links.append(GenerationLink(**{**k,"archive_pin":pin,"anchors":tuple(anchors)}))
        result=ManifestIndex(**{**idx,"links":tuple(links)})
        if result.head!=expected_pin.lineage_head or _canonical(obj)!=raw:
            raise ValueError("manifest head or canonical bytes mismatch")
        return result
    except (UnicodeError,RecursionError,TypeError,KeyError,OverflowError) as exc:
        raise ValueError("manifest invalid bounded JSON") from exc


def _archive_path(root,pin):
    if type(pin) is not ArchivePin:raise ValueError("manifest archive pin")
    return Path(root)/("archive-"+pin.sha256+".json")


def _manifest_path(root,pin):
    _pin(pin)
    return Path(root)/("lineage-"+pin.sha256+".json")


def _publish_or_verify(path,raw,*,max_bytes):
    # Existing immutable path is reusable only with exact bytes; no silent
    # replacement, even if a corrupt file prevents later valid publication.
    try:
        _publish_bytes(path,raw)
    except FileExistsError:
        if _read_bytes(path,byte_count=len(raw),max_bytes=max_bytes)!=raw:
            raise ValueError("manifest content-address collision/corrupt existing file")


def publish_lineage(root,chain,*,expected_head):
    """Store referenced archives first, index last, no mutable latest pointer.

    The caller must independently retain returned ManifestPin. A failure can
    leave unreferenced immutable archive files; no manifest is valid until
    all its references fully verify. Publication is absent-name idempotent.
    """
    raw,pin=encode_manifest(chain,expected_head=expected_head)
    for h in chain.histories:
        archive,observed=encode_archive(h.audit,expected_head=h.pin.journal_head)
        if observed!=h.pin:raise ValueError("manifest archive bytes drift")
        _publish_or_verify(_archive_path(root,observed),archive,max_bytes=observed.byte_count)
    _publish_or_verify(_manifest_path(root,pin),raw,max_bytes=MAX_MANIFEST_BYTES)
    return pin


def restore_lineage(root,*,expected_pin):
    """Exact independent pin -> all referenced histories, no discovery/fallback."""
    _pin(expected_pin)
    raw=_read_bytes(_manifest_path(root,expected_pin),byte_count=expected_pin.byte_count,max_bytes=MAX_MANIFEST_BYTES)
    index=decode_index(raw,expected_pin=expected_pin)
    histories=[];rows=0;tx=0
    for link in index.links:
        if link.transaction_offset!=tx:raise ValueError("manifest archive transaction offset mismatch")
        h=load_archive(_archive_path(root,link.archive_pin),expected_pin=link.archive_pin)
        rows+=len(h.audit.rows);tx+=h.audit.transactions
        if rows>index.row_count or tx>index.transactions:raise ValueError("manifest referenced row/transaction budget")
        histories.append(h)
    chain=KnowledgeLineage(index.genesis,index.links,tuple(histories))
    if (_index(chain)!=index or encode_manifest(chain,expected_head=expected_pin.lineage_head)[1]!=expected_pin):
        raise ValueError("manifest restored lineage/index mismatch")
    return chain
