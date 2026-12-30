"""Read-only qualification of an actual native hippocampal payload.

Payload identity and original native acquisition receipt are necessary, not
sufficient. No replay or inferred answer is used as a new authority.
"""
from dataclasses import dataclass
import json
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.hippocampus import valid_language_replay_payload
from fresh_source_alias_capture import tensor

@dataclass(frozen=True)
class Pin:
    episode: object
    payload: dict
    source: str
    event_id: str
    row: int
    key: str
    target: tuple
    credit_json: str
    query_sha: str
    row_sha: str
    @property
    def credit(self):return json.loads(self.credit_json)

def credit_json(credit):
    return json.dumps(credit,sort_keys=True,separators=(",",":"),allow_nan=False)

class Provenance:
    def __init__(self,writer,hippo,training):
        self.writer=writer;self.hippo=hippo;self.pins={};self.sealed=False
        self.ro=writer.ro
        self.training=training
        self.by_pair={}
        for sid,rec in training.items():
            pair_id=rec["pair_id"]
            if pair_id in self.by_pair:raise ValueError("ambiguous actual training pair")
            self.by_pair[pair_id]=sid
        self.trace_by_source={}
        for ev in writer.fact_bank._events.values():
            sid=ev.annotation_id.removeprefix("train:")
            if sid in self.trace_by_source:raise ValueError("preflight requires single actual capture per source")
            self.trace_by_source[sid]=ev
    def seal(self):self.sealed=True
    def pin(self,episode):
        if self.sealed:return "sealed_acquisition",None
        if not any(e is episode for e in self.hippo.episodes):return "foreign_episode",None
        p=episode[5] if len(episode)>5 else None
        if not valid_language_replay_payload(p):return "invalid_native_payload",None
        credit=p.get("learning_receipt")
        if not isinstance(credit,dict):return "missing_actual_credit",None
        sid=self.by_pair.get(credit.get("pair_id"))
        if sid is None:return "unknown_actual_pair",None
        record=self.training[sid];ev=self.trace_by_source.get(sid)
        if ev is None or credit!=record["actual"][-1]:return "native_receipt_mismatch",None
        if tuple(p["target_ids"])!=ev.payload or tuple(credit["prefix_ids"])+(credit["target_token_id"],)!=ev.payload:return "actual_trace_payload_mismatch",None
        key=p.get("key")
        if type(key)is not str:return "missing_native_key",None
        # The actual original CA3 writer's input and trace are the identity,
        # not target labels from held queries.
        expected=":".join(str(t)for t in (*record["source_ids"],-1,*ev.payload))
        if key!=expected:return "native_input_key_mismatch",None
        row=ev.row
        if not self.writer.row_current(row) or self.writer.rows[row].receipt.source_id!=sid or not self.writer.fact_bank._annotation(ev.cue,ev.annotation_id,row):return "unjoined_current_row",None
        if id(p) in self.pins:return "duplicate_payload",None
        pin=Pin(episode,p,sid,ev.event_id,row,key,ev.payload,credit_json(credit),data_sha256(p["query"]),data_sha256(self.ro.w_ca3_attractors[row]))
        self.pins[id(p)]=pin
        return "pinned_actual_payload",pin
    def qualify(self,p):
        w=self.writer;pin=self.pins.get(id(p))
        if pin is None or pin.payload is not p:return "unissued_payload",None
        if not any(e is pin.episode and len(e)>5 and e[5]is p for e in self.hippo.episodes):return "evicted_or_replaced_episode",None
        if not valid_language_replay_payload(p) or p.get("learning_receipt")!=pin.credit or p.get("key")!=pin.key or tuple(p["target_ids"])!=pin.target or data_sha256(p["query"])!=pin.query_sha:return "changed_actual_payload",None
        if pin.row>=len(w.rows) or not w.row_current(pin.row) or w.rows[pin.row].receipt.source_id!=pin.source:return "stale_event_row",None
        if pin.row>=self.ro.w_ca3_attractors.shape[0]or data_sha256(self.ro.w_ca3_attractors[pin.row])!=pin.row_sha:return "changed_native_row",None
        ev=w.fact_bank._events.get(pin.event_id)
        if ev is None or ev.payload!=pin.target or not w.fact_bank._annotation(ev.cue,ev.annotation_id,pin.row):return "stale_native_trace_event",None
        if self.ro.episode_trace_status(pin.row)!="unique"or tuple(self.ro.episode_trace(pin.row))!=pin.target:return "native_trace_conflict",None
        status,permit=w.qualify_fact(pin.source)
        if permit is None:return "fact_"+status,None
        try:
            if not w.current_fact(pin.source,permit):return "stale_fact_permit",None
            return "qualified_current_source",pin
        finally:w.fact_registry.release(permit)
    def geometry(self,p,pin):
        query=p["query"].detach().float().flatten();row=self.ro.w_ca3_attractors[pin.row]
        resolved,resonance=self.ro.resolve_episode_pole(query)
        normed=torch.nn.functional.normalize(query,dim=0)
        cos=float((normed.double()*torch.nn.functional.normalize(row,dim=0).double()).sum())
        exact=bool(torch.equal(query,row))
        return dict(source=pin.source,row=pin.row,native_resolved=resolved,native_resonance=resonance,same_row=resolved==pin.row,query_row_cosine=cos,query_row_exact=exact,query=tensor(query),row_vector=tensor(row),query_sha=data_sha256(query),row_sha=pin.row_sha,actual_target=list(pin.target),episode_key=pin.key,credit=pin.credit,event_id=pin.event_id)
