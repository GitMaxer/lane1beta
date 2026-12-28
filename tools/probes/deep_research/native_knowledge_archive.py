"""Portable canonical V587 metadata archive; POSIX no-overwrite publication.

Only an independently held byte/head pin admits a bounded archive. Restoration
is historical metadata, never a native journal or a live receipt. A separate
new journal may be compared with the archived current projection only after
fresh, checked native observation and receipt qualification. No answer routing,
source authentication, concurrent owner access or native checkpoint restore.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

from ziwago.organism.trainer_handoff import data_sha256
from .native_knowledge_journal import (
    Claim, Eligibility, JournalAudit, JournalRow, NativeKnowledgeJournal,
    Projection, _clock, _key, _sha, _MAX_ROWS, verify_audit,
)
from .versioned_routes import NativeVersionBinding

SCHEMA = "lane.knowledge.archive.v1"
MAX_BYTES = 24 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ArchivePin:
    sha256: str
    journal_head: str
    byte_count: int

    def __post_init__(self):
        if (not _sha(self.sha256) or not _sha(self.journal_head)
                or type(self.byte_count) is not int or not 1 <= self.byte_count <= MAX_BYTES):
            raise ValueError("archive invalid external pin")


def _pin(pin):
    if type(pin) is not ArchivePin:
        raise ValueError("archive external pin required")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _encode(audit, *, expected_head):
    verify_audit(audit, expected_head=expected_head)
    # Exact canonical serialisation, no pickle, executable objects or tensors.
    # Row/text bounds originate in V587; bytes have a hard envelope limit.
    raw = _canonical({"schema":SCHEMA, "audit":asdict(audit)})
    if not 1 <= len(raw) <= MAX_BYTES:
        raise ValueError("archive byte budget")
    return raw


def encode_archive(audit, *, expected_head):
    raw = _encode(audit, expected_head=expected_head)
    return raw, ArchivePin(hashlib.sha256(raw).hexdigest(), expected_head, len(raw))


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("archive duplicate JSON field")
        out[key] = value
    return out


def _integer(raw):
    if len(raw) > 19 or raw.startswith("-"):
        raise ValueError("archive integer domain")
    n = int(raw)
    if not _clock(n):
        raise ValueError("archive integer domain")
    return n


def _reject_number(raw):
    raise ValueError("archive float/nonfinite forbidden")


def _exact(value, cls):
    if type(value) is not dict or set(value) != {f.name for f in fields(cls)}:
        raise ValueError("archive exact " + cls.__name__ + " fields required")
    return value


def _decode_audit(root):
    if type(root) is not dict or set(root) != {"schema","audit"} or root["schema"] != SCHEMA:
        raise ValueError("archive unknown schema")
    manifest = _exact(root["audit"], JournalAudit)
    raw_rows = manifest["rows"]
    if type(raw_rows) is not list or len(raw_rows) > _MAX_ROWS:
        raise ValueError("archive row budget")
    rows = []
    for raw_row in raw_rows:
        r = _exact(raw_row, JournalRow)
        claim = _exact(r["claim"], Claim)
        if type(claim["key"]) is not list or len(claim["key"]) != 3:
            raise ValueError("archive canonical directed key")
        c = Claim(**{**claim,"key":tuple(claim["key"])})
        b = NativeVersionBinding(**_exact(r["binding"], NativeVersionBinding))
        rows.append(JournalRow(**{**r,"claim":c,"binding":b}))
    return JournalAudit(**{**manifest,"rows":tuple(rows)})


def _active(rows,key,valid_at,known_at):
    # Independent forward interpreter; same per-source latest interval policy.
    chosen = {}
    for r in rows:
        c = r.claim
        if (r.transaction <= known_at and c.key == key and c.valid_from <= valid_at
                and (c.valid_to is None or valid_at < c.valid_to)):
            chosen[c.source] = r
    return tuple(chosen[s] for s in sorted(chosen))


@dataclass(frozen=True, slots=True)
class RestoredHistory:
    pin: ArchivePin
    audit: JournalAudit

    def __post_init__(self):
        _pin(self.pin)
        raw, p = encode_archive(self.audit, expected_head=self.pin.journal_head)
        if p != self.pin:
            raise ValueError("archive history/pin mismatch")

    def project(self,key,*,valid_at,known_at,expected_pin):
        if (type(expected_pin) is not ArchivePin or expected_pin != self.pin
                or not _key(key) or not _clock(valid_at) or not _clock(known_at)
                or known_at > self.audit.transactions):
            raise ValueError("archive wrong pin or historical clock")
        selected = _active(self.audit.rows,key,valid_at,known_at)
        values = {r.value_sha256 for r in selected if r.claim.operation=="assert"}
        status = ("unknown" if not selected else "withdrawn" if not values else
                  "agreement" if len(values)==1 else "conflict")
        return Projection(key,valid_at,known_at,self.audit.head,status,
                          tuple(r.version_sha256 for r in selected),
                          next(iter(values)) if status=="agreement" else None)


def decode_archive(raw, *, expected_pin):
    """External byte pin checked before any JSON parsing; exact schema/chain."""
    _pin(expected_pin)
    if (type(raw) is not bytes or len(raw) != expected_pin.byte_count
            or len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=expected_pin.sha256):
        raise ValueError("archive byte pin mismatch")
    try:
        # Flat bounded record schema; Python recursion failure and malformed
        # UTF-8/JSON fail closed. No decoder object hooks besides field checks.
        obj=json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                       parse_int=_integer,parse_float=_reject_number,
                       parse_constant=_reject_number)
        audit=_decode_audit(obj)
        result=RestoredHistory(expected_pin,audit)
    except (UnicodeError, RecursionError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError("archive invalid bounded JSON") from exc
    # Verifies byte-for-byte canonicality and rejects e.g. escaped-key variants,
    # whitespace, negative zero and duplicate-field alternate encodings.
    if _canonical(obj)!=raw:
        raise ValueError("archive noncanonical JSON")
    return result


def _directory(path):
    if os.name!="posix" or not all(hasattr(os,n) for n in ("O_DIRECTORY","O_NOFOLLOW","O_NONBLOCK")):
        raise ValueError("archive filesystem publication requires POSIX support")
    p=Path(path)
    if not p.name or p.name in (".",".."):
        raise ValueError("archive final filename required")
    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    return fd,p.name


def _publish_bytes(path,raw):
    """Same-directory POSIX absent-name publication for already qualified bytes."""
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_BYTES:
        raise ValueError("archive byte budget")
    dirfd,name=_directory(path)
    temporary=".lane-archive-"+secrets.token_hex(16)+".tmp"
    created=False
    try:
        fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=dirfd)
        created=True
        with os.fdopen(fd,"wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary,name,src_dir_fd=dirfd,dst_dir_fd=dirfd,follow_symlinks=False)
        os.fsync(dirfd)
    finally:
        try:
            if created:
                os.unlink(temporary,dir_fd=dirfd)
                os.fsync(dirfd)
        finally:
            os.close(dirfd)


def _read_bytes(path,*,byte_count,max_bytes=MAX_BYTES):
    """Bounded regular final file; bytes still require an external digest."""
    if type(byte_count) is not int or not 1<=byte_count<=max_bytes:
        raise ValueError("archive regular file/byte budget")
    dirfd,name=_directory(path)
    try:
        fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=dirfd)
        with os.fdopen(fd,"rb") as stream:
            info=os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size!=byte_count:
                raise ValueError("archive regular file/byte budget")
            return stream.read(byte_count+1)
    finally:
        os.close(dirfd)


def publish_archive(path,audit,*,expected_head):
    """Exclusive POSIX publish: fsync data, atomic absent-name link, fsync dir.

    Caller owns trusted parent directory path, no concurrent parent rename.
    No overwrite or symlink following at final name. File and directory fsync
    errors raise; if link already succeeded, outcome is uncertain, caller
    should verify pinned bytes instead of assuming rollback. Not a power-loss
    guarantee for filesystems/storage that do not honor fsync.
    """
    raw,pin=encode_archive(audit,expected_head=expected_head)
    _publish_bytes(path,raw)
    return pin


def load_archive(path,*,expected_pin):
    """Bounded regular final file; no logical restoration from an unsigned pin."""
    _pin(expected_pin)
    return decode_archive(_read_bytes(path,byte_count=expected_pin.byte_count),
                          expected_pin=expected_pin)


@dataclass(frozen=True, slots=True)
class Reobservation:
    archive_pin: ArchivePin
    live_head: str
    live_receipt_sha256: str
    key: tuple[str,str,str]
    valid_at: int
    status: str
    matching_versions: tuple[tuple[str,str],...]
    receipt_sha256: str
    execution_permitted: bool=False


def _claim_identity(r):
    c=r.claim
    return (c.key,c.source,c.valid_from,c.valid_to,c.operation,c.source_sha256,r.value_sha256)


def compare_fresh_observations(history, live, query, query_receipt, eligibility, *, expected_pin):
    """Compare metadata with a separately re-observed, already live receipt.

    Requires exact current source set, interval, operation, content SHA and
    value digest, distinct fresh journal genesis, nonreused native chronology
    with new selected step greater than every archived step for that lineage.
    No new eligibility or ID is issued. Chronology/semantic source statements
    are caller attestations; this cannot independently prove physical time.
    """
    if (type(history) is not RestoredHistory or type(expected_pin) is not ArchivePin
            or history.pin!=expected_pin or type(live) is not NativeKnowledgeJournal
            or type(eligibility) is not Eligibility):
        raise ValueError("archive scoped history/live evidence required")
    live.validate_eligibility(query,query_receipt,eligibility)
    p=eligibility.projection
    live_audit=live.audit(expected_head=p.journal_head)
    historical=history.project(p.key,valid_at=p.valid_at,
                              known_at=history.audit.transactions,expected_pin=expected_pin)
    pairs=()
    if live_audit.genesis==history.audit.genesis:
        status="same_journal"
    elif historical.status!="agreement":
        status="historical_not_agreement"
    elif eligibility.status!="eligible_agreement":
        status="live_not_eligible"
    else:
        archived=_active(history.audit.rows,p.key,p.valid_at,history.audit.transactions)
        current=_active(live_audit.rows,p.key,p.valid_at,live_audit.transactions)
        if tuple(map(_claim_identity,archived))!=tuple(map(_claim_identity,current)):
            status="source_set_or_content_changed"
        else:
            historical_max={}
            for r in history.audit.rows:
                k=(r.binding.source_sha256,r.binding.trajectory_id)
                historical_max[k]=max(historical_max.get(k,-1),r.binding.observed_step)
            newer=all(r.binding.observed_step>historical_max[(r.binding.source_sha256,r.binding.trajectory_id)] for r in current)
            try:
                NativeKnowledgeJournal._check_history_lineage(history.audit.rows+live_audit.rows)
                lineage_ok=True
            except ValueError:
                lineage_ok=False
            if not newer or not lineage_ok:
                status="reused_or_contested_chronology"
            else:
                status="matching_fresh_observations"
                pairs=tuple((a.version_sha256,b.version_sha256) for a,b in zip(archived,current,strict=True))
    # No stale result on observed mutation under the exclusive-owner contract.
    live.validate_eligibility(query,query_receipt,eligibility)
    digest=data_sha256(("lane.archive.reobservation.v1",asdict(expected_pin),
                        p.journal_head,eligibility.receipt_sha256,p.key,p.valid_at,status,pairs))
    return Reobservation(expected_pin,p.journal_head,eligibility.receipt_sha256,
                         p.key,p.valid_at,status,pairs,digest)


def validate_reobservation(history, live, query, query_receipt, eligibility, receipt, *, expected_pin):
    if (type(receipt) is not Reobservation or receipt.execution_permitted is not False
            or compare_fresh_observations(history,live,query,query_receipt,eligibility,
                                          expected_pin=expected_pin)!=receipt):
        raise ValueError("archive modified/stale reobservation receipt")
    return True
