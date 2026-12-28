"""Detached byte-budget planning. Never imports Torch, clones, packs, or restores tensors."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
from fractions import Fraction

MAX_ITEMS=24
MAX_STATES=50000
MAX_TICKETS=4096
MAX_ALIAS_REFS=4096
PACK_MIN=1048576

def _nat(v): return type(v) is int and v>=0
def _text(v): return type(v) is str and bool(v)
def _hash(v): return type(v) is str and len(v)==64 and all(x in "0123456789abcdef" for x in v)
def _fingerprint(obj): return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()

@dataclass(frozen=True)
class Item:
    key:str
    raw_bytes:int
    compressed_bytes:int
    packed_ns:int
    raw_ns:int

    @property
    def benefit(self): return self.packed_ns-self.raw_ns

def _items(items):
    items=tuple(items)
    if len(items)>MAX_ITEMS or any(type(i) is not Item for i in items):
        raise ValueError("selection item cap/schema")
    if len({i.key for i in items})!=len(items):raise ValueError("duplicate item")
    for i in items:
        if not _text(i.key) or not all(_nat(x) for x in (i.raw_bytes,i.compressed_bytes,i.packed_ns,i.raw_ns)) or i.raw_bytes==0:
            raise ValueError("invalid measured cost row")
    return tuple(sorted(items,key=lambda i:i.key))

def summarize(items,chosen):
    items=_items(items);keys=tuple(sorted(chosen));s=set(keys)
    if len(s)!=len(keys) or not s<={i.key for i in items}:raise ValueError("invalid choice")
    return {"selected":keys,
            "unique_raw_bytes":sum(i.raw_bytes for i in items if i.key in s),
            "compressed_payload_bytes":sum(i.compressed_bytes for i in items if i.key not in s),
            "codec_payload_bytes":sum(i.raw_bytes if i.key in s else i.compressed_bytes for i in items),
            "predicted_guarded_packet_saving_ns":sum(i.benefit for i in items if i.key in s)}

def solve(items,capacity,*,state_cap=MAX_STATES):
    """Exact Pareto-frontier 0-1; no partial optimum on resource exhaustion."""
    if not _nat(capacity) or type(state_cap) is not int or not 1<=state_cap<=MAX_STATES:
        raise ValueError("invalid byte capacity or planner limit")
    items=_items(items)
    # costs -> (benefit, ordered keys). Higher benefit; then lower bytes;
    # then lexical keys (deterministic). No rounded byte bucketing.
    frontier={0:(0,())}
    for i in items:
        if i.benefit<=0 or i.raw_bytes>capacity:continue
        nxt=dict(frontier)
        for cost,(gain,ks) in frontier.items():
            n=cost+i.raw_bytes
            if n>capacity:continue
            val=(gain+i.benefit,ks+(i.key,))
            old=nxt.get(n)
            if old is None or val[0]>old[0] or (val[0]==old[0] and val[1]<old[1]):
                nxt[n]=val
            if len(nxt)>state_cap:raise ValueError("selection frontier cap exceeded")
        best=-1;frontier={}
        for cost,(gain,ks) in sorted(nxt.items()):
            if gain>best:frontier[cost]=(gain,ks);best=gain
    w,(gain,keys)=min(frontier.items(),key=lambda x:(-x[1][0],x[0],x[1][1]))
    return summarize(items,keys)

def baseline(items,capacity,kind):
    items=_items(items)
    if not _nat(capacity):raise ValueError("invalid byte capacity")
    if kind=="all_or_none":
        chosen=[i.key for i in items] if sum(i.raw_bytes for i in items)<=capacity else []
    elif kind in ("uniform_first_fit","greedy_density"):
        order=items if kind=="uniform_first_fit" else sorted(
            (i for i in items if i.benefit>0),key=lambda i:(-Fraction(i.benefit,i.raw_bytes),i.key))
        chosen=[]
        for i in order:
            if i.raw_bytes<=capacity:chosen.append(i.key);capacity-=i.raw_bytes
    else:raise ValueError("unknown comparator")
    return summarize(items,chosen)

@dataclass(frozen=True)
class Fact:
    """Caller-attested quiescent inventory. No pointers retained in plan."""
    path:str
    object_id:str
    storage_id:str
    storage_bytes:int
    raw_bytes:int
    version:int
    digest:str
    field:str
    cpu:bool=True
    fp32:bool=True
    safe_geometry:bool=True  # exact native eligibility checks, caller attested
    selected_path:bool=True  # False for non-eligible tensor reached through tree

def _facts(facts):
    f=tuple(facts)
    if len(f)>4096:raise ValueError("inventory cap exceeded")
    if len({x.path for x in f})!=len(f):raise ValueError("duplicate path")
    objects={};storages={}
    for x in sorted(f,key=lambda x:x.path):
        if type(x) is not Fact or not all(_text(v) for v in (x.path,x.object_id,x.storage_id,x.field)):
            raise ValueError("malformed inventory")
        if not all(_nat(v) for v in (x.raw_bytes,x.storage_bytes,x.version)) or not _hash(x.digest):
            raise ValueError("unverified version/content")
        if not all(type(v) is bool for v in (x.cpu,x.fp32,x.safe_geometry,x.selected_path)):
            raise ValueError("invalid inventory flags")
        sig=(x.storage_id,x.storage_bytes,x.raw_bytes,x.version,x.digest,x.cpu,x.fp32,x.safe_geometry)
        if x.object_id in objects and objects[x.object_id]!=sig:raise ValueError("same object inconsistent identity")
        objects[x.object_id]=sig
        storages.setdefault(x.storage_id,set()).add(x.object_id)
    candidates={}
    for x in sorted(f,key=lambda x:x.path):
        if x.selected_path and x.field in ("u_syn","eligibility"):
            if not x.cpu:raise ValueError("mixed device")
            if x.fp32 and x.raw_bytes>=PACK_MIN:
                if not x.safe_geometry or x.raw_bytes!=x.storage_bytes or len(storages[x.storage_id])!=1:
                    raise ValueError("unsupported candidate storage/view alias")
                candidates.setdefault(x.object_id,x)
    if len(candidates)>MAX_ITEMS:raise ValueError("selection item cap")
    return tuple(sorted(f,key=lambda x:x.path)),candidates

@dataclass(frozen=True)
class Measured:
    """Frozen exact-content performance row; stale content uses stock, no byte cache."""
    path:str
    digest:str
    raw_bytes:int
    compressed_bytes:int
    packed_ns:int
    raw_ns:int

class DetachedLedger:
    """Reference-count accounting model, NOT native weakref or actual allocations.

    Caller must bind each unique *new clone storage* to a ticket, and report
    alias lifetimes. Same source object across snapshots is new storage.
    Plans and simulated storage references expire independently: ending owner
    does not release the charges held by a view or traceback.
    """
    def __init__(self,owner,nonce,limit):
        if not _text(owner) or not _text(nonce) or not _nat(limit):
            raise ValueError("malformed owner/nonce/budget")
        self.owner=owner;self.nonce=nonce;self.limit=limit
        self.active=True;self.valid=True;self.live=0;self.peak=0;self.epoch=0
        self._storage={};self._seen=set()
    def end(self):
        self.active=False;self.epoch+=1
    def reserve(self,owner,nonce,plan,facts,measured,tickets):
        """Atomic admission of all simulated new allocation tickets, or none.

        No actual clone or memo is produced. Live state, exact immutable plan,
        inventory, version/hash, owner/nonce and current budget must still match.
        """
        try:
            now=make_plan(self,owner,nonce,facts,measured)
            if now!=plan or plan["status"]!="selected":raise ValueError("stale or absent selected plan")
            expected=tuple(plan["selection"]["selected"])
            if set(tickets)!=set(expected) or len(tickets)!=len(expected):
                raise ValueError("invalid allocation binding")
            ids=list(tickets.values())
            if len(self._seen)+len(ids)>MAX_TICKETS:raise ValueError("lifetime ticket cap")
            if any(not _text(x) or x in self._seen for x in ids) or len(set(ids))!=len(ids):
                raise ValueError("clone storage ticket reuse")
            _,cs=_facts(facts);amount=sum(cs[x].raw_bytes for x in expected)
            if amount!=plan["selection"]["unique_raw_bytes"] or amount>self.limit-self.live:
                raise ValueError("budget changed")
        except (ValueError,TypeError,KeyError,AttributeError):
            return False
        for key in expected:
            self._storage[tickets[key]]=[cs[key].raw_bytes,1]
            self._seen.add(tickets[key])
        self.live+=amount;self.peak=max(self.peak,self.live);self.epoch+=1
        return True
    def add_alias(self,ticket):
        if ticket not in self._storage:raise ValueError("unknown storage")
        if self._storage[ticket][1]>=MAX_ALIAS_REFS:
            self.valid=False;self.epoch+=1;raise ValueError("alias reference cap")
        self._storage[ticket][1]+=1;self.epoch+=1
    def drop(self,ticket):
        if ticket not in self._storage:
            self.valid=False;self.epoch+=1
            return False
        row=self._storage[ticket];row[1]-=1
        if row[1]==0:
            self.live-=row[0];del self._storage[ticket]
        self.epoch+=1;return True

def make_plan(ledger,owner,nonce,facts,measured):
    """Only exact observed performance matches are candidates; unknown remain packed.

    Detached simulation of admission. Runtime would independently verify actual
    owner lease, no-grad, source snapshot/bytes, storage layout, lifetime, all
    rollback checks, fresh clone allocation and actual memo/alias semantics.
    """
    try:
        if not ledger.active or not ledger.valid or (owner,nonce)!=(ledger.owner,ledger.nonce):
            raise ValueError("owner/nonce/accounting invalid")
        fs,cs=_facts(facts)
        m=tuple(measured)
        if len(m)>4096 or any(type(x) is not Measured for x in m) or len({x.path for x in m})!=len(m):
            raise ValueError("invalid performance table")
        by={x.path:x for x in m}
        items=[]
        for k,x in cs.items():
            row=by.get(x.path)
            if row is None or row.digest!=x.digest or row.raw_bytes!=x.raw_bytes:continue
            items.append(Item(k,row.raw_bytes,row.compressed_bytes,row.packed_ns,row.raw_ns))
        sel=solve(items,ledger.limit-ledger.live)
        binding=_fingerprint({"owner":owner,"nonce":nonce,"epoch":ledger.epoch,
                              "facts":[asdict(x) for x in fs],
                              "table":[asdict(x) for x in sorted(m,key=lambda y:y.path)]})
        return {"status":"selected" if sel["selected"] else "packed","fingerprint":binding,
                "live_bytes":ledger.live,"remaining_bytes":ledger.limit-ledger.live,
                "known_cost_objects":len(items),"eligible_objects":len(cs),
                "unknown_cost_objects":len(cs)-len(items),
                "selection_payload_scope":"known_cost_objects_only", "selection":sel}
    except (ValueError,TypeError,KeyError,AttributeError):
        return {"status":"packed","reason":"unsupported_stale_or_bounded_planner_refusal"}

