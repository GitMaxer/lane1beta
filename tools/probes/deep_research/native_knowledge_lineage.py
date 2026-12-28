"""Cross-session pinned history lineage (V589).

Only independently admitted V588 data-only histories may be linked. Each
new session declares the exact previous global stream version, while local
V587 journal transaction ancestry remains intact. No archived row is live,
no answer or native ID is routed, no checkpoint or journal is reanimated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import secrets

from ziwago.organism.trainer_handoff import data_sha256
from .native_knowledge_archive import ArchivePin, RestoredHistory
from .native_knowledge_journal import (
    NativeKnowledgeJournal, Projection, _clock, _key, _name, _sha,
)

MAX_GENERATIONS=64
MAX_LINEAGE_ROWS=4096
MAX_STREAMS_PER_KEY=32


@dataclass(frozen=True, slots=True)
class StreamAnchor:
    key: tuple[str,str,str]
    source: str
    first_local_version: str
    previous_global_version: str|None

    def __post_init__(self):
        if (not _key(self.key) or not _name(self.source)
                or not _sha(self.first_local_version)
                or (self.previous_global_version is not None and not _sha(self.previous_global_version))):
            raise ValueError("lineage invalid stream anchor")


@dataclass(frozen=True, slots=True)
class GenerationLink:
    ordinal: int
    transaction_offset: int
    archive_pin: ArchivePin
    previous_head: str
    anchors: tuple[StreamAnchor,...]
    head: str


def _link(previous,ordinal,offset,pin,anchors):
    head=data_sha256(("lane.knowledge.lineage.generation.v1",previous,ordinal,offset,
                      asdict(pin),tuple(asdict(x) for x in anchors)))
    return GenerationLink(ordinal,offset,pin,previous,anchors,head)


def _stream(row):
    return row.claim.key,row.claim.source


def _lineage(row):
    return row.binding.source_sha256,row.binding.trajectory_id


def _firsts(history):
    starts={}
    for row in history.audit.rows:
        starts.setdefault(_stream(row),row)
    return starts


def _anchors(history,heads):
    return tuple(StreamAnchor(key,source,row.version_sha256,heads.get((key,source)))
                 for (key,source),row in sorted(_firsts(history).items()))


@dataclass(frozen=True, slots=True)
class KnowledgeLineage:
    """Immutable metadata chain; append returns a new independent view.

    Commit clocks are local to each V587 journal. The generation offset is
    the sum of preceding journal transaction counts; historical known_at is
    on that global logical axis, not wall clock or native physical tick.
    """
    genesis: str
    links: tuple[GenerationLink,...] = ()
    histories: tuple[RestoredHistory,...] = ()

    @classmethod
    def empty(cls):
        return cls(data_sha256(("lane.knowledge.lineage.genesis.v1",secrets.token_hex(32))))

    def __post_init__(self):
        if (not _sha(self.genesis) or type(self.links) is not tuple
                or type(self.histories) is not tuple
                or len(self.links)!=len(self.histories) or len(self.links)>MAX_GENERATIONS):
            raise ValueError("lineage invalid generation inventory")
        total=0;offset=0;prev=self.genesis
        heads={};stream_counts={};genesis_ids=set();versions=set();maximum={};all_rows=[]
        for i,(link,history) in enumerate(zip(self.links,self.histories,strict=True),start=1):
            if (type(link) is not GenerationLink or type(history) is not RestoredHistory
                    or type(link.archive_pin) is not ArchivePin or type(link.anchors) is not tuple
                    or any(type(a) is not StreamAnchor for a in link.anchors)
                    or not _clock(link.ordinal) or not _clock(link.transaction_offset)
                    or history.pin!=link.archive_pin or not history.audit.rows
                    or history.audit.genesis in genesis_ids):
                raise ValueError("lineage invalid/reused/empty generation")
            total+=len(history.audit.rows)
            if total>MAX_LINEAGE_ROWS:
                raise ValueError("lineage history budget")
            expected=_anchors(history,heads)
            if link!=_link(prev,i,offset,history.pin,expected):
                raise ValueError("lineage wrong head, generation order or source ancestry")
            genesis_ids.add(history.audit.genesis)
            old_maximum=maximum.copy()
            for row in history.audit.rows:
                if row.version_sha256 in versions:
                    raise ValueError("lineage reused local version")
                versions.add(row.version_sha256)
                source=_lineage(row)
                if source in old_maximum and row.binding.observed_step<=old_maximum[source]:
                    raise ValueError("lineage stale cross-session source chronology")
                maximum[source]=max(maximum.get(source,-1),row.binding.observed_step)
                stream=_stream(row)
                if stream not in heads:
                    stream_counts[stream[0]]=stream_counts.get(stream[0],0)+1
                    if stream_counts[stream[0]]>MAX_STREAMS_PER_KEY:
                        raise ValueError("lineage source-stream budget")
                heads[stream]=row.version_sha256
                all_rows.append(row)
            offset+=history.audit.transactions
            prev=link.head
        # Source SHA + trajectory + real attested step/tick/predecessor;
        # numeric episode IDs and journal genesis are local session identities.
        NativeKnowledgeJournal._check_history_lineage(tuple(all_rows))

    @property
    def head(self):
        return self.links[-1].head if self.links else self.genesis

    @property
    def transactions(self):
        return sum(h.audit.transactions for h in self.histories)

    @property
    def row_count(self):
        return sum(len(h.audit.rows) for h in self.histories)

    def required_anchors(self,history,*,expected_head):
        """Preview required explicit version references; does not append."""
        if expected_head!=self.head or type(history) is not RestoredHistory:
            raise ValueError("lineage stale head or unadmitted history")
        heads={}
        for h in self.histories:
            for r in h.audit.rows:heads[_stream(r)]=r.version_sha256
        return _anchors(history,heads)

    def append(self,history,*,anchors,expected_head,expected_pin):
        if (not _sha(expected_head) or expected_head!=self.head
                or type(history) is not RestoredHistory
                or type(expected_pin) is not ArchivePin or history.pin!=expected_pin
                or type(anchors) is not tuple or any(type(a) is not StreamAnchor for a in anchors)):
            raise ValueError("lineage stale head, archive pin or anchor schema")
        if len(self.links)>=MAX_GENERATIONS or self.row_count+len(history.audit.rows)>MAX_LINEAGE_ROWS:
            raise ValueError("lineage generation/history budget")
        required=self.required_anchors(history,expected_head=expected_head)
        if anchors!=required:
            raise ValueError("lineage explicit source ancestry mismatch")
        link=_link(expected_head,len(self.links)+1,self.transactions,expected_pin,anchors)
        return KnowledgeLineage(self.genesis,self.links+(link,),self.histories+(history,))

    def project(self,key,*,valid_at,known_at,expected_head):
        """Global historical metadata with no live eligibility."""
        if (not _sha(expected_head) or expected_head!=self.head
                or not _key(key) or not _clock(valid_at) or not _clock(known_at)
                or known_at>self.transactions):
            raise ValueError("lineage stale head or invalid temporal query")
        selected={}
        for link,history in zip(self.links,self.histories,strict=True):
            for row in history.audit.rows:
                c=row.claim
                if (link.transaction_offset+row.transaction<=known_at and c.key==key
                        and c.valid_from<=valid_at and (c.valid_to is None or valid_at<c.valid_to)):
                    selected[c.source]=row
        active=tuple(selected[s] for s in sorted(selected))
        values={r.value_sha256 for r in active if r.claim.operation=="assert"}
        status=("unknown" if not active else "withdrawn" if not values else
                "agreement" if len(values)==1 else "conflict")
        return Projection(key,valid_at,known_at,self.head,status,
                          tuple(r.version_sha256 for r in active),
                          next(iter(values)) if status=="agreement" else None)
