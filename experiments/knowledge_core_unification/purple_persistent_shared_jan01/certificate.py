"""Derived numeric page seals under existing complete issuance.
No source authority, field cache, raw duplicate, or retained old issued M.
"""
from dataclasses import dataclass
from hashlib import sha256
import struct
from time import perf_counter
from ..hkb.contract import encode,require
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor,lookup,seal
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued
from ..purple_compact_walsh_jan01.walsh import walsh_decode,WalshCache
from ..hkb.compact_batch import factor_decode
from ..purple_shared_basis_jan01.gate import SharedGate,Issued,match
from ..purple_integer_residual_jan01.gate import IntegerGate
from ..purple_integer_residual_jan01.fast_gate import FastIntegerGate
from .gate import PersistentSharedGate
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
TYPES=(PersistentSharedGate,PersistentCompactGate)
def digest(x):return sha256(encode(x)).hexdigest()

def validate_issue(x,already_current=False):
    require(type(x)in (CompactIssued,Issued)and type(x.gate)in TYPES and (already_current or x.current()),'stale or foreign source issuance')
    g=x.gate;m=x.memory;inv=records(x.root)
    expected={s.key:descriptor(s)for p in x.pages for s in p.slots}
    require(expected==inv and len(expected)==x.count==sum(len(p.slots)for p in x.pages),'incomplete source descriptor inventory')
    require(set(g._page_pins)=={id(p)for p in x.pages}and all(g._page_pins[id(p)][0]is p and g._page_pins[id(p)][1]==p.seal for p in x.pages),'incomplete current page pins')
    require(g._source_root is x.root and x.source_seal==seal(x.root),'foreign source root')
    return inv

def decode(x,page,cache=None):
    if type(x)is Issued:return page.decode(x.memory.policy,x.memory.templates,x.gate.cache)
    if cache is not None:
        require(type(cache)is WalshCache,'typed geometry cache')
        return walsh_decode(page,cache)
    return factor_decode(page,None)

def check_fields(x,page,fields,inv):
    require(type(fields)is dict and set(fields)=={s.key for s in page.slots},'incomplete numeric page')
    for s in page.slots:
        f=fields[s.key]
        require(s.mask==f.mask and descriptor(s)==inv.get(s.key),'numeric slot/mask mismatch')
    return fields

def proof(x,s,f):
    fact=factual(x.memory.owner,_probe(s.key))
    require(fact.evidence.status=='observed'and fact.paired.rows and Slot.from_facts(s.key,fact)==s and descriptor(s)==lookup(x.root,s.key),'source pin mismatch')
    ok=match(f,fact.paired,x.memory.policy)if type(x)is Issued else _same_field(f,fact.paired)
    require(ok,'source numeric mismatch')
    return fact

def dependency(x,p):
    if type(x)is Issued:
        ids,_,_=p.metadata(x.memory.policy);needed=set(ids)-{0};return digest(tuple((i,q)for i,q in x.memory.templates if i in needed))
    return 'none'

def numeric_pin(fields):
    # Binary exact IEEE field digest, deterministic for a fixed decoder,
    # no JSON float formatting or quantization and no source value cache.
    h=sha256()
    for k in sorted(fields):
        name=encode(k);rows=fields[k].rows;h.update(struct.pack('<IH',len(name),len(rows)));h.update(name)
        for i,l,p in rows:h.update(struct.pack('<BB3d',i,l,*p))
    return h.hexdigest()
@dataclass(frozen=True)
class PagePin:
    identity:int
    seal:str
    dependency:str
    content:str
    slots:int
    def wire(self):return (self.identity,self.seal,self.dependency,self.content,self.slots)
@dataclass(frozen=True)
class Certificate:
    owner:int
    gate:int
    issue:int
    epoch:int
    generation:str
    source_seal:str
    pages:tuple
    pin:str
    def payload(self):return (self.owner,self.gate,self.issue,self.epoch,self.generation,self.source_seal,tuple(p.wire()for p in self.pages))
    def intact(self):return self.pin==digest(self.payload())and len({p.identity for p in self.pages})==len(self.pages)
    def bytes(self):return len(encode(self.payload()))+64
    def matches(self,x):
        return self.intact()and self.owner==id(x.memory.owner)and self.gate==id(x.gate)and self.issue==id(x)and self.epoch==x.epoch and self.generation==x.generation and self.source_seal==x.source_seal and tuple(p.identity for p in self.pages)==tuple(id(p)for p in x.pages)
    def current(self,x):return x.current()and self.matches(x)
def audit(x,cache=None,prior=None,cap=64<<10):
    t=perf_counter();inv=validate_issue(x);old={}
    if prior is not None:
        require(type(prior)is Certificate and prior.intact()and prior.owner==id(x.memory.owner)and prior.gate==id(x.gate)and prior.epoch<=x.epoch,'foreign prior content certificate')
        old={p.identity:p for p in prior.pages}
    pins=[];decoded=checked=reused=0
    for p in x.pages:
        dep=dependency(x,p);prev=old.get(id(p))
        if prev is not None and prev.seal==p.seal and prev.dependency==dep and prev.slots==len(p.slots):
            content=prev.content;reused+=1
        else:
            fields=check_fields(x,p,decode(x,p,cache),inv);decoded+=1
            for s in p.slots:proof(x,s,fields[s.key]);checked+=1
            content=numeric_pin(fields)
        pins.append(PagePin(id(p),p.seal,dep,content,len(p.slots)))
    payload=(id(x.memory.owner),id(x.gate),id(x),x.epoch,x.generation,x.source_seal,tuple(p.wire()for p in pins));cert=Certificate(*payload[:6],tuple(pins),digest(payload))
    require(cert.bytes()<=cap,'certificate budget');require(cert.current(x),'changed source during certificate')
    return cert,dict(ms=(perf_counter()-t)*1e3,decoded_pages=decoded,source_fact_reads=checked,reused_pages=reused,bytes=cert.bytes(),budget=cap,slots=len(inv))
def certified_decode(x,p,inv,cache,certificate):
    v=check_fields(x,p,decode(x,p,cache),inv)
    if certificate is not None:
        cp=next((z for z in certificate.pages if z.identity==id(p)),None)
        require(cp is not None and cp.seal==p.seal and cp.dependency==dependency(x,p)and cp.slots==len(p.slots)and cp.content==numeric_pin(v),'decoded content certificate mismatch')
    return v
