"""V594: exact query receipt for actually retained earlier native recall.

Observe stock DualHippocampus.verify return using a bounded Python profile
hook; do not wrap/replace the method (native dispatch depends on identity).
A retained recall is eligible only when its tick, IDs, scores, actual slot
codes and same query-window revision are witnessed in this very prefill and
the owner reports the original retained tuple inside the stock theta age.
No new vote, answer, weight or stock recall route is created.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import sys
from contextlib import contextmanager

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from .native_dht_version_window import VersionedExactDHT
from .native_knowledge_journal import NativeKnowledgeJournal,_key,_clock,_sha
from .native_current_source_vote_preview import (
    _read_only_learning_flags,conservative_vote_intersection,_ids,
)

_VERIFY=DualHippocampus.verify
_TICK=DualHippocampus.tick
_PREPARE=ZiwagoPureSynapticDialogueOrganismV14._prepare_language_query
_EVIDENCE=DualHippocampus.language_evidence
MAX_CALLS=16


def _scores(x,n):
    return (type(x) in (tuple,list) and len(x)==n and
            all(type(v) in (int,float) and math.isfinite(v) for v in x))


def _codes(x):
    return (type(x) is tuple and len(x)==4 and
            all(type(c) is tuple and c and all(type(v) is int and v>=0 for v in c) for c in x))


@dataclass(frozen=True,slots=True)
class PhysicalRecall:
    hip_tick:int
    chemistry_tick:int
    moe_tick:int
    revision:str
    codes:tuple
    ids:tuple
    scores:tuple
    receipt_sha256:str

    def __post_init__(self):
        if (not _clock(self.hip_tick) or not _clock(self.chemistry_tick) or not _clock(self.moe_tick)
                or not _sha(self.revision) or not _codes(self.codes) or type(self.ids) is not tuple
                or not _ids(self.ids) or not self.ids or type(self.scores) is not tuple
                or not _scores(self.scores,len(self.ids)) or not _sha(self.receipt_sha256)
                or self.receipt_sha256!=_digest(self.hip_tick,self.chemistry_tick,self.moe_tick,self.revision,self.codes,self.ids,self.scores)):
            raise ValueError("physical recall malformed receipt")


def _digest(hip_tick,chem_tick,moe_tick,revision,codes,ids,scores):
    return data_sha256(("lane.physical.recall.v1",hip_tick,chem_tick,moe_tick,revision,codes,ids,scores))


def make_recall(hip_tick,chem_tick,moe_tick,revision,codes,ids,scores):
    return PhysicalRecall(hip_tick,chem_tick,moe_tick,revision,codes,ids,scores,
                          _digest(hip_tick,chem_tick,moe_tick,revision,codes,ids,scores))


def select_observed_recall(captures,*,expected_revision,current_tick,prior_tuple,
                           recalled_ids,recall_scores,retained_previous_tick,theta_age,
                           prefill_hip_tick):
    """Match only this prefill's actual successful verifier receipt.

    Pure selection aid; only internal callers using the actual profile hook
    have access to physically observed evidence. No owner authority granted.
    """
    if (type(captures) is not tuple or len(captures)>MAX_CALLS
            or any(type(c) is not PhysicalRecall for c in captures)
            or not _sha(expected_revision) or not _clock(current_tick)
            or not _clock(prefill_hip_tick) or current_tick<prefill_hip_tick
            or not _ids(recalled_ids) or not _scores(recall_scores,len(recalled_ids))
            or type(retained_previous_tick) is not bool
            or type(theta_age) not in (int,float) or not math.isfinite(theta_age) or theta_age<=0):
        raise ValueError("physical recall receipt selection scope")
    if len({c.hip_tick for c in captures})!=len(captures):
        raise ValueError("physical recall ambiguous successful tick")
    if not recalled_ids:return None
    ids=tuple(recalled_ids);scores=tuple(float(v) for v in recall_scores)
    if retained_previous_tick:
        if (type(prior_tuple) not in (tuple,list) or len(prior_tuple)!=3
                or not _clock(prior_tuple[0]) or not _ids(prior_tuple[1])
                or not _scores(prior_tuple[2],len(prior_tuple[1]))
                or tuple(prior_tuple[1])!=ids or tuple(float(v) for v in prior_tuple[2])!=scores
                or not 0<=current_tick-prior_tuple[0]<theta_age):
            return None
        wanted=prior_tuple[0]
    else:wanted=current_tick
    if not prefill_hip_tick<wanted<=current_tick:return None
    matches=[c for c in captures if c.hip_tick==wanted and c.ids==ids and c.scores==scores and c.revision==expected_revision]
    return matches[0] if len(matches)==1 else None


@contextmanager
def _observe_verifier(core,hip,window,revision):
    """Profile only return from exact stock verifier called by stock tick."""
    if sys.getprofile() is not None:
        raise ValueError("physical recall profiler already occupied")
    seen=[];errors=[];calls=0
    d=hip.episodic.vsa_dht
    def profile(frame,event,arg):
        nonlocal calls
        if event!="return" or frame.f_code is not _VERIFY.__code__:
            return
        if frame.f_locals.get("self") is not hip:
            return
        calls+=1
        if calls>MAX_CALLS:
            if not errors:errors.append("verifier call budget")
            return
        try:
            if frame.f_back is None or frame.f_back.f_code is not _TICK.__code__ or frame.f_locals.get("theta_gate") is not True:
                raise ValueError("not a stock physical tick verifier")
            if type(arg) is not dict:
                raise ValueError("missing actual return")
            ids=arg["recalled_episode_ids"];scores=arg["recall_scores"]
            if not _ids(ids) or not _scores(scores,len(ids)):raise ValueError("invalid native recall")
            if not ids:return
            if (arg["theta_gate"]["allowed"] is not True or frame.f_locals.get("gate_allowed") is not True
                    or not window.current(d,revision)):
                raise ValueError("unqualified observed recall gate/revision")
            raw_code=frame.f_locals["slot_codes"]
            if type(raw_code) not in (tuple,list):raise ValueError("missing actual native query code")
            code=tuple(raw_code)
            if not _codes(code):raise ValueError("missing actual native query code")
            seen.append(make_recall(hip.tick_n,core.chemistry.tick,core.moe_cortex.global_clock_tick,revision,
                                    code,tuple(ids),tuple(float(v) for v in scores)))
        except (ValueError,TypeError,KeyError,AttributeError,RuntimeError,OverflowError) as exc:
            errors.append(str(exc))
    sys.setprofile(profile)
    try:yield seen,errors
    finally:sys.setprofile(None)


def preview_prepared_recall(core,window,journal,*,prompt,key,valid_at,
                            expected_head,expected_revision,disposable=False):
    """Matched legacy V592 gate and observed earlier-recall gate, same prefill."""
    if (disposable is not True or type(core) is not ZiwagoPureSynapticDialogueOrganismV14
            or type(window) is not VersionedExactDHT or type(journal) is not NativeKnowledgeJournal
            or not _key(key) or not _clock(valid_at) or not _sha(expected_head)
            or type(prompt) is not str or not prompt.strip() or len(prompt)>512
            or journal.head!=expected_head or getattr(core,"episodic_token_evidence_enabled",True) is not True
            or getattr(core._prepare_language_query,"__func__",None) is not _PREPARE):
        raise ValueError("physical recall preview scope")
    life=core.life;hip=life.hippo;h=hip.episodic;d=h.vsa_dht
    if (type(hip) is not DualHippocampus or getattr(hip.tick,"__func__",None) is not _TICK
            or getattr(hip.verify,"__func__",None) is not _VERIFY or getattr(hip.language_evidence,"__func__",None) is not _EVIDENCE
            or journal._hip is not h or journal._window is not window or not window.current(d,expected_revision)):
        raise ValueError("physical recall stock current owner")
    journal._check_live(expected_revision)
    tokens=core.encode_text(prompt)
    if type(tokens) is not list or not 1<=len(tokens)<=64:
        raise ValueError("physical recall prompt token budget")
    start=core.chemistry.tick;hip_start=hip.tick_n
    writer=data_sha256(core.spiking_language_loop.w_projector)
    with _read_only_learning_flags(core):
        raw_query=core.compute_stimulus_vec64(tokens)
        bindings=core.role_filler_binder.extract_slot_bindings(prompt)
        with _observe_verifier(core,hip,window,expected_revision) as (captures,errors):
            q,poles,_=core._prepare_language_query(prompt,raw_query,use_ngrams=False,
                enable_multi_hop=False,role_filler_bindings=bindings,fast=True,hippocampal_learning_override=False)
        q=core._decoder_query(q,poles)
        if errors:raise ValueError("physical recall invalid observation: "+"; ".join(errors))
        out=life._last_hippo
        if (out is None or core.chemistry.tick<=start or hip.tick_n<hip_start
                or core.chemistry.tick!=core.moe_cortex.global_clock_tick or not window.current(d,expected_revision)):
            raise ValueError("physical recall invalid after-prefill state")
        votes,status,diag=hip.language_evidence(out,q,[],return_diagnostics=True,capture_vote_ancestry=True)
        recalled=tuple(diag["recalled_episode_ids"]);scores=tuple(diag["recall_scores"]);retained=diag["retained_previous_tick"]
        if (not _ids(recalled) or not _scores(scores,len(recalled)) or type(retained) is not bool
                or (retained and bool(out.recalled_episode_ids))
                or any(not start<=c.chemistry_tick<=core.chemistry.tick or not start<=c.moe_tick<=core.moe_cortex.global_clock_tick
                       for c in captures)):
            raise ValueError("physical recall malformed stock diagnostic")
        # V592 comparator on the last-tick state, with prior-tick refusal.
        last=out.hippo;codes=h.modality_codes(last.ec,dg=last.dg,ca3=last.ca3)
        final_receipt=window.query(d,codes,expected_revision=expected_revision,top_k=min(1024,max(1,len(d.episodes_vsa))))
        baseline_q=journal.qualify(key,codes,final_receipt,valid_at=valid_at,expected_head=expected_head,
                                   expected_revision=expected_revision)
        baseline_ids=baseline_q.eligible_ids if baseline_q.status=="eligible_agreement" else ()
        baseline=conservative_vote_intersection(votes,diag["vote_winning_episode_ids"],diag["vote_owner_episode_ids"],
                                                recalled,baseline_ids,retained_previous_tick=retained)
        cycle=(hip.theta._cycle_steps if hip.theta.mode=="token" else 1000.0/(hip.theta.freq_hz*hip.theta.dt))
        chosen=select_observed_recall(tuple(captures),expected_revision=expected_revision,current_tick=hip.tick_n,
                         prior_tuple=hip._language_recall,recalled_ids=recalled,recall_scores=scores,
                         retained_previous_tick=retained,theta_age=cycle,prefill_hip_tick=hip_start)
        bound_q=None;bound_receipt=None
        if chosen is None:
            current=conservative_vote_intersection(votes,diag["vote_winning_episode_ids"],diag["vote_owner_episode_ids"],
                                                  recalled,(),retained_previous_tick=retained)
        else:
            bound_receipt=window.query(d,chosen.codes,expected_revision=expected_revision,top_k=min(1024,max(1,len(d.episodes_vsa))))
            bound_q=journal.qualify(key,chosen.codes,bound_receipt,valid_at=valid_at,expected_head=expected_head,
                                    expected_revision=expected_revision)
            if not journal.validate_eligibility(chosen.codes,bound_receipt,bound_q):
                raise ValueError("physical recall exact source receipt invalid")
            eligible=bound_q.eligible_ids if bound_q.status=="eligible_agreement" else ()
            current=conservative_vote_intersection(votes,diag["vote_winning_episode_ids"],diag["vote_owner_episode_ids"],
                                                  recalled,eligible,retained_previous_tick=False)
    if (not window.current(d,expected_revision) or journal.head!=expected_head
            or data_sha256(core.spiking_language_loop.w_projector)!=writer):
        raise ValueError("physical recall changed native memory/readout")
    return dict(baseline=baseline,observed=current,captures=tuple(captures),selected=chosen,qualification=bound_q,
                exact_receipt=bound_receipt,final_query_sha256=final_receipt.query_sha256,
                selected_query_differs_from_final=chosen is not None and chosen.codes!=tuple(codes),
                native_recalled_ids=recalled,native_recall_status=status,
                retained_previous_tick=retained,physical_ticks=core.chemistry.tick-start,
                execution_permitted=False)
