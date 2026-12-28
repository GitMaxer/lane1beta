"""V592: read-only Pool C vote-ancestry preview on actual native prefill.

Conservative policy: an exact raw max score is retainable only if at least
one actual tied winning native episode is qualified by the current journal
and current exact/stock recall. Never reconstruct lower-scoring votes, add
candidate IDs, alter logits or route an answer. Caller supplies semantic key;
this experiment does not infer a key from text.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from contextlib import contextmanager

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from .native_knowledge_journal import NativeKnowledgeJournal,_key,_clock,_sha
from .native_dht_version_window import VersionedExactDHT

_STOCK_PREPARE=ZiwagoPureSynapticDialogueOrganismV14._prepare_language_query
_STOCK_EVIDENCE=DualHippocampus.language_evidence


def _ids(x):
    return type(x) in (tuple,list) and all(type(v) is int and v>=0 for v in x) and len(set(x))==len(x)


@dataclass(frozen=True,slots=True)
class VotePreview:
    raw_votes:tuple
    retained_votes:tuple
    witnesses:tuple
    status:str
    execution_permitted:bool=False


def conservative_vote_intersection(raw,winners,owners,recalled,eligible,*,retained_previous_tick=False):
    """Pure filter on actual max vote provenance. Invalid provenance refuses."""
    if (type(raw) is not dict or type(winners) is not dict or type(owners) is not dict
            or set(raw)!=set(winners) or set(raw)!=set(owners)
            or not _ids(recalled) or not _ids(eligible) or type(retained_previous_tick) is not bool):
        raise ValueError("vote preview invalid provenance inventory")
    r=set(recalled);e=set(eligible)&r
    retained=[];evidence=[];rows=[]
    for token,value in sorted(raw.items()):
        if (type(token) is not int or token<0 or type(value) is not float or not math.isfinite(value) or value<=0
                or not _ids(winners[token]) or not _ids(owners[token])
                or not winners[token] or not set(winners[token])<=set(owners[token])<=r):
            raise ValueError("vote preview invalid raw score ancestry")
        rows.append((token,value))
        witness=tuple(sorted(set(winners[token])&e))
        if witness and not retained_previous_tick:
            retained.append((token,value));evidence.append((token,witness))
    status=("retained_previous_tick_refused" if retained_previous_tick else
            "retained_current_witness" if retained else "no_current_winning_witness")
    return VotePreview(tuple(rows),tuple(retained),tuple(evidence),status)


@contextmanager
def _read_only_learning_flags(core):
    mapping=((core,"learning_enabled"),(core.life,"learning_enabled"),
             (core.spiking_language_loop,"learning_enabled"),(core,"online_learning_enabled"),
             (core,"dialogue_writes_enabled"))
    old=[]
    try:
        for obj,name in mapping:
            if type(getattr(obj,name,None)) is not bool:
                raise ValueError("vote preview missing stock learning flag")
            old.append((obj,name,getattr(obj,name)));setattr(obj,name,False)
        yield
    finally:
        for obj,name,value in reversed(old):setattr(obj,name,value)


def preview_native_current_source(core,window,journal,*,prompt,key,valid_at,
                                  expected_head,expected_revision,disposable=False):
    """Actual target-blind native prefill followed by stock Pool C and filter.

    Native physical query dynamics do advance on the disposable owner; no
    learning, no output generation, no DHT write or new answer votes admitted.
    A retained previous-tick recall is explicitly refused rather than attaching
    it to the current modality codes.
    """
    if (disposable is not True or type(core) is not ZiwagoPureSynapticDialogueOrganismV14
            or type(window) is not VersionedExactDHT or type(journal) is not NativeKnowledgeJournal
            or not _key(key) or not _clock(valid_at) or not _sha(expected_head)
            or type(prompt) is not str or not prompt.strip() or len(prompt)>512
            or journal.head!=expected_head
            or getattr(core,"episodic_token_evidence_enabled",True) is not True
            or getattr(core._prepare_language_query,"__func__",None) is not _STOCK_PREPARE):
        raise ValueError("vote preview scope")
    life=core.life;hip=life.hippo;h=hip.episodic;d=h.vsa_dht
    if (type(hip) is not DualHippocampus or getattr(hip.language_evidence,"__func__",None) is not _STOCK_EVIDENCE
            or journal._hip is not h or journal._window is not window or not window.current(d,expected_revision)):
        raise ValueError("vote preview current native source owner required")
    journal._check_live(expected_revision)
    tokens=core.encode_text(prompt)
    if type(tokens) is not list or not 1<=len(tokens)<=64:
        raise ValueError("vote preview prompt token budget")
    tick=core.chemistry.tick
    writer=data_sha256(core.spiking_language_loop.w_projector)
    with _read_only_learning_flags(core):
        raw_query=core.compute_stimulus_vec64(tokens)
        bindings=core.role_filler_binder.extract_slot_bindings(prompt)
        q,poles,_=core._prepare_language_query(prompt,raw_query,use_ngrams=False,
                         enable_multi_hop=False,role_filler_bindings=bindings,fast=True,
                         hippocampal_learning_override=False)
        q=core._decoder_query(q,poles)
        out=life._last_hippo
        if core.chemistry.tick<=tick or core.moe_cortex.global_clock_tick!=core.chemistry.tick or out is None:
            raise ValueError("vote preview missing physical query receipt")
        if not window.current(d,expected_revision):
            raise ValueError("vote preview physical query changed native DHT")
        votes,status,diag=hip.language_evidence(out,q,[],return_diagnostics=True,capture_vote_ancestry=True)
        if not _ids(diag.get("recalled_episode_ids")) or type(diag.get("retained_previous_tick")) is not bool:
            raise ValueError("vote preview malformed stock recall diagnostic")
        retained=diag["retained_previous_tick"];rec=tuple(diag["recalled_episode_ids"])
        state=out.hippo
        codes=h.modality_codes(state.ec,dg=state.dg,ca3=state.ca3)
        receipt=window.query(d,codes,expected_revision=expected_revision,top_k=min(1024,max(1,len(d.episodes_vsa))))
        qualified=journal.qualify(key,codes,receipt,valid_at=valid_at,expected_head=expected_head,
                                  expected_revision=expected_revision)
        if not journal.validate_eligibility(codes,receipt,qualified):
            raise ValueError("vote preview invalid exact eligibility")
        eligible=qualified.eligible_ids if qualified.status=="eligible_agreement" else ()
        preview=conservative_vote_intersection(votes,diag["vote_winning_episode_ids"],
                                                diag["vote_owner_episode_ids"],rec,eligible,
                                                retained_previous_tick=retained)
    if (not window.current(d,expected_revision) or journal.head!=expected_head
            or data_sha256(core.spiking_language_loop.w_projector)!=writer):
        raise ValueError("vote preview changed memory/readout after inference")
    return dict(preview=preview,qualification=qualified,receipt=receipt,
                native_recalled_ids=rec,native_recall_status=status,
                retained_previous_tick=retained,physical_ticks=core.chemistry.tick-tick,
                execution_permitted=False)
