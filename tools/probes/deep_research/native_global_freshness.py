"""Research-only global source freshness fence, no semantic query or answers.

Immutable audited journal projections at a predeclared world time. Revalidate
actual current recall owners against native replay/4-address binding and an
exact read-only resident query. Intersect only original winning vote ancestry;
never invent a lower score, replace an answer, whitelist output or claim
factual truth. No current-tick receipt => refuse.
"""
from dataclasses import dataclass,asdict
from ziwago.organism.trainer_handoff import data_sha256
from .native_knowledge_journal import JournalAudit,NativeKnowledgeJournal,verify_audit,_clock
from .native_dht_version_window import VersionedExactDHT
from .memory import EpisodeVersion
from .versioned_routes import capture_native_version_binding
from .native_current_source_vote_preview import conservative_vote_intersection

@dataclass(frozen=True)
class GlobalFence:
    audit:JournalAudit
    expected_head:str
    valid_at:int
    projections:tuple

def capture_global_fence(journal,*,valid_at):
    if type(journal) is not NativeKnowledgeJournal or not _clock(valid_at):raise ValueError("global fence scope")
    head=journal.head;audit=journal.audit(expected_head=head)
    keys=sorted({r.claim.key for r in audit.rows})
    if not keys or len(keys)>256:raise ValueError("global fence key budget")
    projections=tuple(journal.project(k,valid_at=valid_at,known_at=journal.transaction,expected_head=head) for k in keys)
    return GlobalFence(audit,head,valid_at,projections)

def qualify_global_freshness(hip,fence,query):
    if type(fence) is not GlobalFence or not _clock(fence.valid_at):raise ValueError("global fence invalid")
    verify_audit(fence.audit,expected_head=fence.expected_head)
    selected={}
    for row in reversed(fence.audit.rows):
        c=row.claim
        if c.valid_from<=fence.valid_at and (c.valid_to is None or fence.valid_at<c.valid_to):
            selected.setdefault((c.key,c.source),row)
    keys=sorted({r.claim.key for r in fence.audit.rows})
    if tuple(p.key for p in fence.projections)!=tuple(keys):raise ValueError("global projection inventory changed")
    by_key={};eligible=[]
    d=hip.vsa_dht
    w=VersionedExactDHT(d,scope=data_sha256(("global-current-source",fence.expected_head)),quiescent=True)
    try:
        rev=w.revision
        if len(w.resident_ids)>1024:raise ValueError("global diagnostic resident budget")
        receipt=w.query(d,query,expected_revision=rev,top_k=max(1,len(w.resident_ids)))
        w.validate_receipt(d,query,receipt)
        hits={h[0] for h in receipt.hits}
        for projection in fence.projections:
            k=projection.key;rows=tuple(selected[s] for s in sorted(selected) if s[0]==k)
            values={r.value_sha256 for r in rows if r.claim.operation=="assert"}
            expected="unknown" if not rows else "withdrawn" if not values else "conflict" if len(values)>1 else "agreement"
            if (projection.journal_head!=fence.expected_head or projection.valid_at!=fence.valid_at or
                projection.known_at!=fence.audit.transactions or projection.status!=expected or projection.execution_permitted or
                projection.versions!=tuple(r.version_sha256 for r in rows) or
                projection.value_sha256!=(next(iter(values)) if expected=="agreement" else None)):
                raise ValueError("global projection tampered")
            missing=[]
            for row in rows:
                c=row.claim
                version=EpisodeVersion(c.key,row.version_sha256,str(c.native_episode_id),c.source_sha256,
                                       c.valid_from,c.valid_to,row.transaction,c.previous)
                try:valid=capture_native_version_binding(hip,version)==row.binding
                except (ValueError,TypeError,RuntimeError,IndexError,KeyError,OverflowError,StopIteration,AttributeError):valid=False
                if not valid or c.native_episode_id not in hits:missing.append(c.native_episode_id)
            active=[r.claim.native_episode_id for r in rows if r.claim.operation=="assert"]
            allowed=active if expected=="agreement" and not missing else []
            eligible.extend(allowed)
            by_key["/".join(k)]=dict(status="binding_unavailable" if missing else expected,active=active,missing=missing,eligible=allowed)
        if not w.current(d,rev):raise RuntimeError("freshness diagnostic changed live DHT")
        return dict(eligible_ids=sorted(set(eligible)),by_key=by_key,exact_resident_receipt=asdict(receipt),
                    journal_head=fence.expected_head,valid_at=fence.valid_at,execution_permitted=False)
    finally:w.close(d,expected_revision=w.revision)

def fresh_current_votes(raw,diagnostics,actual_ids,actual_scores,eligible):
    # No previous tick proof is manufactured. The current native receipt must
    # match the stock vote computation's recalled episode inventory exactly.
    direct=(diagnostics.get("retained_previous_tick") is False and list(actual_ids)==diagnostics.get("recalled_episode_ids")
            and list(actual_scores)==diagnostics.get("recall_scores"))
    return conservative_vote_intersection(raw,diagnostics["vote_winning_episode_ids"],diagnostics["vote_owner_episode_ids"],
                 diagnostics["recalled_episode_ids"],eligible,retained_previous_tick=not direct)
