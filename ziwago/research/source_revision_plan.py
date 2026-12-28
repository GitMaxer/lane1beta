"""Research-only exact source-key absence-to-knowledge revision planner.

No fuzzy matching or automatic native deletion. Caller-attested source scope
and verified actual resident snapshots plus explicit issued source-row binding.
Only original active EOS teacher receipts may be selected for retraction.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_source_gate import parse_source_key
from .weighted_teacher_ledger import receipt
from ziwago.organism.trainer_handoff import data_sha256
import re
def valid_digest(x):return type(x) is str and bool(re.fullmatch(r"[0-9a-f]{64}",x))
def valid_key(k):return type(k) is tuple and len(k)>0 and all(type(i) is int and i>=0 for i in k)
@dataclass(frozen=True)
class NativeSourceInventory:
    scope:str
    stage:int
    owner_sha256:str
    entries:tuple
    def sha256(self):return data_sha256((self.scope,self.stage,self.owner_sha256,self.entries))
    def values(self):
        if not valid_digest(self.scope) or not valid_digest(self.owner_sha256) or type(self.stage) is not int or self.stage<0 or type(self.entries) is not tuple:raise ValueError("invalid native source inventory")
        values={};ids=set()
        for key,target,eid in self.entries:
            if not valid_key(key) or not valid_key(target) or type(eid) is not int or eid<0 or eid in ids:raise ValueError("invalid native source entry")
            ids.add(eid);values.setdefault(key,set()).add(target)
        return values

def observe_native_inventory(core,scope,stage):
    if not valid_digest(scope) or type(stage) is not int or stage<0:raise ValueError("invalid native source inventory scope/stage")
    before=data_sha256(core.export_runtime_state());episodic=core.life.hippo.episodic;entries=[]
    for ep in episodic.episodes:
        pl=ep[5];key=parse_source_key(pl);eid=pl["dht_episode_id"];target=tuple(pl["target_ids"])
        if eid not in episodic.vsa_dht.episodes_vsa:raise ValueError("unresident native source")
        entries.append((key,target,eid))
    if data_sha256(core.export_runtime_state())!=before:raise ValueError("native source inventory changed")
    z=NativeSourceInventory(scope,stage,before,tuple(entries));z.values();return z

@dataclass(frozen=True)
class BoundTeacherSource:
    scope:str
    inventory_sha256:str
    key:tuple
    case_id:str
    teacher_receipt:str
    def digest(self):return data_sha256((self.scope,self.inventory_sha256,self.key,self.case_id,self.teacher_receipt))
def bind_observed_row(inv,key,cap,w):
    if not valid_key(key) or not valid_digest(inv.sha256()):raise ValueError("source binding key")
    return BoundTeacherSource(inv.scope,inv.sha256(),key,cap.case_id,receipt(cap,w))

def plan(original,current,*,scope,expected_original,expected_current,negative_bindings,positive_bindings,ledger,expected_ledger,eos):
    if (original.scope!=scope or current.scope!=scope or original.sha256()!=expected_original or current.sha256()!=expected_current or current.stage<=original.stage
        or ledger.sha256()!=expected_ledger or type(eos) is not int):raise ValueError("stale or foreign revision anchor")
    old=original.values();now=current.values();positive={};selected=[];seen=set()
    for b,declared,cap,w in positive_bindings:
        if (type(b) is not BoundTeacherSource or b.scope!=scope or b.inventory_sha256!=expected_current or b.digest()!=declared or cap.case_id!=b.case_id or receipt(cap,w)!=b.teacher_receipt or cap.case_id in seen):raise ValueError("invalid current positive teacher binding")
        seen.add(cap.case_id)
        y=tuple(cap.targets.tolist());known=now.get(b.key,set())
        if len(known)!=1 or not y or y!=next(iter(known)):raise ValueError("teacher does not observe entire unambiguous current source target")
        positive[b.key]=b
    seen=set()
    for b,declared in negative_bindings:
        if (type(b) is not BoundTeacherSource or b.scope!=scope or b.inventory_sha256!=expected_original or b.digest()!=declared or b.case_id in seen):raise ValueError("invalid original negative teacher binding")
        seen.add(b.case_id);row=ledger.active.get(b.case_id)
        if row is None or row[0]!=b.teacher_receipt or not len(row[2]) or any(t!=eos for t in row[2].tolist()) or b.key in old:raise ValueError("original negative source not bound to absent key")
        if b.key in positive and len(now.get(b.key,set()))==1:selected.append((b.case_id,b.teacher_receipt))
    return dict(retract=tuple(selected),original_sha256=expected_original,current_sha256=expected_current,ledger_sha256=expected_ledger,scope=scope,execution_permitted=False)
