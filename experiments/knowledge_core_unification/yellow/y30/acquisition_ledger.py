"""Actual repeated native capture ledger and source-qualified replay pins.

One source may be acquired many times; pair identity and concrete native
trace event are distinct from source row identity. No held targets.
"""
from dataclasses import dataclass
import copy
from replay_provenance import Pin,Provenance,credit_json
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.hippocampus import valid_language_replay_payload

def req(v,m):
    if not v:raise ValueError(m)

@dataclass(frozen=True)
class Acquisition:
    source:str
    pair_id:str
    native_key:str
    event_id:str
    row:int
    target:tuple
    credit_json:str

class AcquisitionLedger:
    def __init__(self,cap=512):
        req(type(cap)is int and 0<cap<=4096,"bounded acquisition ledger");self.cap=cap;self.records={};self._wave=None;self._schedule=();self._writes=[];self._traces=[];self._pairs=[];self._sealed=False
    def begin(self,wave,schedule):
        req(not self._sealed and self._wave is None and type(wave)is int and wave>=1 and type(schedule)in (list,tuple)and 0<len(schedule)<=self.cap,"actual bounded wave")
        req(all(type(x)is str and x for x in schedule),"actual scheduled source IDs")
        self._wave=wave;self._schedule=tuple(schedule);self._writes=[];self._traces=[];self._pairs=[]
    def observe(self,r):
        req(self._wave is not None and not self._sealed,"active actual acquisition")
        if r["stage"]=="relation_ca3_write":self._writes.append(copy.deepcopy(r))
        elif r["stage"]=="relation_native_trace":self._traces.append(copy.deepcopy(r))
        elif r["stage"]=="native_pair_credit":self._pairs.append(copy.deepcopy(r))
    def finish(self):
        n=len(self._schedule);req(self._wave is not None and len(self._writes)==len(self._traces)==len(self._pairs)==n and len(self.records)+n<=self.cap,"complete actual source capture inventory")
        staged={}
        event_ids={r.event_id for r in self.records.values()}
        for i,(sid,w,t,p)in enumerate(zip(self._schedule,self._writes,self._traces,self._pairs)):
            req(w["index"]==t["index"]==i and w["source"]==t["source"]==sid and p["wave"]==self._wave and p["lesson_id"]==f"wave{self._wave}-{i}-{sid}","exact actual source/capture/pair order")
            req(w["row"]==t["row"]and t["fact_status"]=="QUALIFIED","actual qualified row and trace")
            target=tuple(t["actual_training_target_ids"]);req(target and target[-1]==50256 and tuple(w["training_response_content_ids"])+(50256,)==target,"actual source-captured trace")
            credit=p["actual"];req(len(credit)==len(target)and all(r["pair_id"]==p["pair_id"]and r["target_position"]==j and r["target_token_id"]==target[j]and tuple(r["prefix_ids"])==target[:j]for j,r in enumerate(credit)),"exact original native pair credit")
            pair_id=p["pair_id"];event_id=t["event_id"];req(pair_id not in self.records and pair_id not in staged and event_id not in event_ids,"unique actual capture/pair identities")
            event_ids.add(event_id);key=":".join(str(v)for v in (*w["source_ids"],-1,*target))
            staged[pair_id]=Acquisition(sid,pair_id,key,event_id,w["row"],target,credit_json(credit[-1]))
        self.records.update(staged);self._wave=None;self._schedule=();self._writes=[];self._traces=[];self._pairs=[]
        return tuple(staged.values())
    def seal(self):req(self._wave is None,"no open actual acquisition");self._sealed=True

class RepeatedProvenance(Provenance):
    def __init__(self,writer,hippo,ledger):
        req(type(ledger)is AcquisitionLedger and ledger._sealed,"actual completed acquisition ledger")
        self.writer=writer;self.hippo=hippo;self.pins={};self.sealed=False;self.ro=writer.ro;self.acquisitions=dict(ledger.records)
    def pin(self,episode):
        if self.sealed:return "sealed_acquisition",None
        if not any(e is episode for e in self.hippo.episodes):return "foreign_episode",None
        p=episode[5]if len(episode)>5 else None
        if not valid_language_replay_payload(p):return "invalid_native_payload",None
        credit=p.get("learning_receipt")
        if not isinstance(credit,dict):return "missing_actual_credit",None
        a=self.acquisitions.get(credit.get("pair_id"))
        if a is None:return "unknown_actual_pair",None
        ev=self.writer.fact_bank._events.get(a.event_id)
        if ev is None or credit_json(credit)!=a.credit_json:return "native_receipt_mismatch",None
        if tuple(p["target_ids"])!=a.target or ev.payload!=a.target or p.get("key")!=a.native_key:return "actual_trace_payload_mismatch",None
        if ev.annotation_id!="train:"+a.source or ev.row!=a.row:return "actual_capture_mismatch",None
        if a.row>=len(self.writer.rows)or not self.writer.row_current(a.row)or self.writer.rows[a.row].receipt.source_id!=a.source or not self.writer.fact_bank._annotation(ev.cue,ev.annotation_id,a.row):return "unjoined_current_row",None
        if id(p)in self.pins:return "duplicate_payload",None
        pin=Pin(episode,p,a.source,a.event_id,a.row,a.native_key,a.target,a.credit_json,data_sha256(p["query"]),data_sha256(self.ro.w_ca3_attractors[a.row]))
        self.pins[id(p)]=pin;return "pinned_actual_payload",pin
