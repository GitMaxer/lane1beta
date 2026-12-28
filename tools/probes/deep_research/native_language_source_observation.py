"""Experimental native terminal language episode chronology attestation.

Caller supplies a curated source fact; native training must actually reach the
stock terminal store. No synthetic episode, answer override, or native default
change. Failure does not roll back preceding training; permitted only on a
disposable owner. Source digest is the extracted record, not full source bytes.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from ziwago.app.data import TokenizedDialogPair
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.integrated import IntegratedOrganism
from .native_dht_version_window import VersionedExactDHT
from .native_knowledge_journal import Claim,NativeKnowledgeJournal,_key,_name,_clock,_sha

_STOCK_TRAIN=ZiwagoPureSynapticDialogueOrganismV14.train_wave_with_neuromodulator_reward
_STOCK_CREDIT=IntegratedOrganism.record_credit
_STOCK_STORE=DualHippocampus.store_episode

def _text(x,max_len):
    return type(x) is str and 0<len(x)<=max_len and bool(x.strip()) and not any(ord(c)<32 or ord(c)==127 or 0xD800<=ord(c)<=0xDFFF for c in x)

@dataclass(frozen=True,slots=True)
class SourceFact:
    key:tuple[str,str,str]
    source:str
    url:str
    publication:str
    valid_from:int
    prompt:str
    answer:str
    def __post_init__(self):
        if (not _key(self.key) or not _name(self.source) or not _clock(self.valid_from)
                or not _text(self.url,1024) or not self.url.startswith("https://")
                or not _text(self.publication,10) or not _text(self.prompt,512) or not _text(self.answer,128)):
            raise ValueError("language source fact schema")
        if date.fromisoformat(self.publication).isoformat()!=self.publication:
            raise ValueError("language source canonical publication date")

    def digest(self):
        return data_sha256(("curated.source.fact.v1",self.key,self.source,self.url,self.publication,self.valid_from,self.answer))

def observe_source_fact(core,window,journal,fact,*,expected_head,expected_revision,previous=None,modules=("hippocampus",),recovery_windows=0,query_mode="native",disposable=False):
    """Observe exactly one terminal store from actual public training entry."""
    if (disposable is not True or type(fact) is not SourceFact
            or type(window) is not VersionedExactDHT or type(journal) is not NativeKnowledgeJournal
            or modules not in (("hippocampus",),("hippocampus","spiking"))
            or query_mode not in ("native","consistent","phase")
            or type(recovery_windows) is not int or not 0<=recovery_windows<=2
            or (recovery_windows and modules!=("hippocampus","spiking"))
            or not _sha(expected_head) or journal.head!=expected_head
            or type(core) is not ZiwagoPureSynapticDialogueOrganismV14
            or getattr(core.train_wave_with_neuromodulator_reward,"__func__",None) is not _STOCK_TRAIN):
        raise ValueError("language source observation scope")
    if query_mode=="phase":
        from ziwago.cognition.language.query_preparation import validate_phase_map
        validate_phase_map(getattr(core,"voice_phase_map",None))
    life=core.life;hip=life.hippo;native=hip.episodic;d=native.vsa_dht
    if recovery_windows and getattr(life.cfg,"language_full_window",False) is not True:
        raise ValueError("language source recovery requires stock full temporal window")
    if (type(life) is not IntegratedOrganism or getattr(life.record_credit,"__func__",None) is not _STOCK_CREDIT
            or type(hip) is not DualHippocampus or not window.current(d,expected_revision)):
        raise ValueError("language source current native owner required")
    # Ensure the journal is paired with this exact live native window before
    # irreversible teacher training on the explicitly disposable owner.
    journal._check_live(expected_revision)
    if journal._hip is not native or journal._window is not window:
        raise ValueError("language source foreign journal")
    original=hip.store_episode
    if "store_episode" in vars(hip) or getattr(original,"__func__",None) is not _STOCK_STORE:
        raise ValueError("language source stock store required")
    s=core.encode_text(fact.prompt);r=core.encode_text(fact.answer)
    if not (type(s) is list and type(r) is list and 1<=len(s)<=64 and 1<=len(r)<=32
            and core.eos_token_id not in r and core.eos_token_id not in s):
        raise ValueError("language source bounded prompt/target tokens")
    pair=TokenizedDialogPair(fact.source,s,r)
    expected=list(r)+[core.eos_token_id]
    if not set(expected)<=set(core.spiking_language_loop.token_ids):
        raise ValueError("language source output vocabulary must be fixed before observation")
    if "spiking" in modules and set(core.spiking_language_loop.token_ids)!=set(core._id_to_token_raw):
        raise ValueError("language source stock spiking training requires preregistered full loaded vocabulary")
    pair_id=core._training_pair_id(pair);source_sha=fact.digest()
    # Validate all predictable ledger admissions before real teacher training.
    proposed=Claim(fact.key,fact.source,fact.valid_from,None,"assert",previous,d.next_ep_id,source_sha)
    stream=(fact.key,fact.source)
    if (journal._heads.get(stream)!=previous or proposed.native_episode_id in journal._used
            or len(journal.rows)>=journal._max_rows
            or (stream not in journal._heads and sum(k==fact.key for k,_ in journal._heads)>=journal._max_sources)
            or any(row.binding.source_sha256==source_sha and row.binding.trajectory_id==fact.source for row in journal.rows)
            or len(d.episodes_vsa)>=1024):
        raise ValueError("language source stale predecessor, duplicate chronology or budget")
    before_ids=set(d.episodes_vsa);before_tick=core.chemistry.tick
    if type(before_tick) is not int or before_tick<0 or core.moe_cortex.global_clock_tick!=before_tick:
        raise ValueError("language source preflight physical clock mismatch")
    captured=[]
    def terminal(*args,**kw):
        if captured or "chronology" in kw or d.next_ep_id!=proposed.native_episode_id:raise ValueError("language source ambiguous terminal store")
        p=kw.get("language_payload");lr=p.get("learning_receipt") if type(p) is dict else None
        tick=core.chemistry.tick
        if (type(lr) is not dict or p.get("target_ids")!=expected
                or lr.get("pair_id")!=pair_id or lr.get("target_position")!=len(expected)-1
                or lr.get("target_token_id")!=expected[-1] or lr.get("prefix_ids")!=expected[:-1]
                or lr.get("cue_source")!="mesh_presented_input"
                or lr.get("loss_status") not in ("scored","eventless","not_computed_by_scope","not_updated")
                or type(tick) is not int or tick<=before_tick or core.moe_cortex.global_clock_tick!=tick):
            raise ValueError("language source terminal receipt/tick mismatch")
        kw["chronology"]=dict(source_sha256=source_sha,trajectory_id=fact.source,step=0,tick=tick,previous_tick=None)
        eid=d.next_ep_id
        admitted=original(*args,**kw)
        captured.append((eid,admitted,tick,dict(lr)))
        return admitted
    hip.store_episode=terminal
    try:
        report=core.train_wave_with_neuromodulator_reward([pair],training_modules=list(modules),
            **({"mesh_recovery_extra_windows":recovery_windows} if recovery_windows else {}),
            **({"query_preparation_mode":query_mode} if query_mode!="native" else {}))
    finally:
        del hip.store_episode
    if len(captured)!=1 or captured[0][1] is not True:
        raise ValueError("language source terminal episode not actually admitted")
    eid,_,tick,lr=captured[0];after_ids=set(d.episodes_vsa)
    if after_ids-before_ids!={eid}:
        raise ValueError("language source unexpected native allocation")
    rev=window.refresh(d,expected_revision=expected_revision,added=(eid,),removed=tuple(sorted(before_ids-after_ids)))
    query=d.episode_slot_codes[eid]
    receipt=window.query(d,query,expected_revision=rev,top_k=min(1024,max(1,len(after_ids))))
    if eid!=proposed.native_episode_id:
        raise ValueError("language source allocator mismatch")
    row,=journal.commit(((proposed,query,receipt),),expected_head=expected_head,expected_revision=rev)
    return dict(row=row,query=query,receipt=receipt,terminal_receipt=lr,terminal_tick=tick,
                physical_ticks=core.chemistry.tick-before_tick,train_report=report,declared_training_recovery_windows=recovery_windows,declared_training_query_mode=query_mode,
                execution_permitted=False)
