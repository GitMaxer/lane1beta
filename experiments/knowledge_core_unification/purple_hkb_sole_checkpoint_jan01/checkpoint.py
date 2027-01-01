"""Exact compact sole-M checkpoint; no raw numeric M or cold planner allocation.
Trusted caller pins full bytes; revalidate actual complete source and every
numeric field before the new guarded carrier is exposed. Not a signed record.
"""
from dataclasses import dataclass
from hashlib import sha256
from base64 import b64encode,b64decode
from types import MappingProxyType
from ..hkb.contract import encode,decode,keys,require
from ..hkb.body import KnowledgeBody
from ..hkb.superposition import Slot
from ..hkb.compact_hybrid import CompactPage,_wire,MODES
from ..purple_hkb_checkpoint_jan01.checkpoint import LIMIT,digest,hexsha,operation_proof,op_wire,op_load,Capture
from ..purple_compact_sole_jan01.carrier import CompactM,CodecPolicy,page_valid,valid_slot
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued,initial_descriptors,verify,combined_cost
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal

SCHEMA='hkb.sole-checkpoint.v1'

def page_wire(p):return dict(width=p.width,geo=p.geo,mode=p.mode,seal=p.seal,slots=[(s.key,hex(s.mask),s.proof) for s in p.slots],payload=b64encode(p.payload).decode('ascii'))

def page_load(o,raw,policy):
    keys(raw,'width geo mode seal slots payload');w=raw['width'];geo=raw['geo'];mode=raw['mode'];ss=raw['slots'];b=raw['payload'];pin=raw['seal']
    require(type(w)is int and w in (256,512) and geo in ('flat','hybrid','bound') and type(mode)is int and mode in MODES and hexsha(pin) and type(ss)is list and 0<len(ss)<=128 and type(b)is str and len(b)<=4*((13*w+258)//3),'bounded page metadata')
    slots=[]
    for row in ss:
        require(type(row)is list and len(row)==3 and type(row[0])is list and type(row[1])is str and len(row[1])<=18,'slot schema');k,m,s=row;n=int(m,16);require(hex(n)==m,'canonical mask');slot=Slot(tuple(k),n,s);require(valid_slot(slot),'valid compact slot');slots.append(slot)
    payload=b64decode(b,validate=True);require(b64encode(payload).decode('ascii')==b and len(payload)<=13*w+256,'bounded payload')
    s=tuple(slots);require(sha256(_wire(o,s,w,policy.seed,geo,mode,payload)).hexdigest()==pin,'compact page seal mismatch')
    p=CompactPage(o,s,w,policy.seed,geo,mode,payload,pin)
    # This marker is provisional byte validation only. The independent full
    # verify below decodes actual data and checks every field and inventory.
    object.__setattr__(p,'_validated',pin);require(page_valid(p,o,policy),'compact page policy');return p

def policy_load(p):
    require(type(p)is list and len(p)==7 and type(p[0])is list,'policy tuple')
    return CodecPolicy(tuple(p[0]),*p[1:])

def bootstrap(owner,policy,cap,pages,epoch,generation,directory):
    require(type(owner)is KnowledgeBody and type(cap)is int and 0<cap<=2**31 and epoch==owner._atlas.epoch and all(p in owner.roles for p in policy.predicates),'same owner policy/budget')
    inc=Incidence(owner);expected,reads=initial_descriptors(owner,inc,policy);root,n=apply(None,expected)
    m=CompactM.assemble(owner,policy,epoch,pages);require(m.generation==generation and seal(root)==directory,'exact memory/source pin')
    pins,metrics=verify(m,root,len(expected));cost=combined_cost(m,inc,root)
    require(cost['combined']<=cap and owner._atlas.epoch==epoch,'initial budget or concurrent source')
    # Same bootstrap fields as current CompactGate, but use fully verified
    # exact pages rather than allocating and immediately throwing away a cold M.
    b=object.__new__(CompactGate);b.owner=owner;b.predicates=policy.predicates;b.policy=policy;b.combined_budget=cap;b.incidence=inc;b.guard=OwnerGuard(owner)
    b._source_root=root;b._serial=0;b.plan=None;b.pending=None;b._page_pins=pins;b._pending_operations=()
    b.issued=CompactIssued(b,m,epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**inc.metrics)))
    require(b.issued.current(),'restored compact source changed');return b

def capture(body,*,pending_operations=()):
    require(type(body)is CompactGate and type(pending_operations)is tuple,'exact sole carrier');state=body._state();m=body.issued.memory
    require(body.plan is None and m.content_current(),'prepared/corrupt carrier');source=decode(body.owner.dumps(),16<<20);prev=source;pending=None
    if body.pending is not None:
        d=body.pending;require(0<len(pending_operations)<=64 and tuple(operation_proof(o,body.owner)for o in pending_operations)==body._pending_operations,'exact pending input batch required')
        n=d.metrics['writes'];require(type(n)is int and 0<=n<=len(source['actions']),'pending journal length');prev=source|{'actions':source['actions'][:-n]if n else source['actions']}
        pending=dict(operations=[op_wire(x)for x in pending_operations],proofs=body._pending_operations,affected=d.affected)
    else:require(not pending_operations and body.issued.current(),'current sole issuance')
    o=dict(version=SCHEMA,epoch=state[0],generation=state[1],directory=state[2],owner=body.owner._owner.namespace,journal=source,cap=body.combined_budget,policy=m.policy.wire(),prior=dict(epoch=m.epoch,generation=m.generation,directory=seal(body.issued.root),journal_sha256=digest(encode(prev)),pages=[page_wire(p)for p in m.pages]),pending=pending)
    raw=encode(o);require(len(raw)<=LIMIT and body._state()==state and body.owner.dumps()==encode(source) and body.issued.memory is m and body.plan is None,'capture bound/state changed')
    if pending is not None:restore(raw,expected_sha256=digest(raw))
    return Capture(raw,digest(raw),state[0],pending is not None)

def restore(raw,*,expected_sha256):
    require(hexsha(expected_sha256) and type(raw)is bytes and 0<len(raw)<=LIMIT and digest(raw)==expected_sha256,'trusted checkpoint pin mismatch')
    o=decode(raw,LIMIT);keys(o,'version epoch generation directory owner journal cap policy prior pending');require(o['version']==SCHEMA and encode(o)==raw and type(o['epoch'])is int and hexsha(o['directory']),'checkpoint schema')
    p=o['prior'];keys(p,'epoch generation directory journal_sha256 pages');require(type(p['epoch'])is int and hexsha(p['generation']) and hexsha(p['directory'])and hexsha(p['journal_sha256']),'prior seal');source=o['journal'];require(type(source)is dict and type(source.get('actions'))is list,'source journal')
    if o['pending'] is None:jp=source;require(o['epoch']==p['epoch'] and o['generation']==p['generation'],'live state')
    else:
        q=o['pending'];keys(q,'operations proofs affected');require(type(q['operations'])is list and 0<len(q['operations'])<=64 and o['generation'] is None,'pending state');n=o['epoch']-p['epoch'];require(0<=n<=len(source['actions']),'pending delta');jp=source|{'actions':source['actions'][:-n]if n else source['actions']}
    journal=encode(jp);require(digest(journal)==p['journal_sha256'],'prior journal changed');owner=KnowledgeBody.loads(journal);require(owner._owner.namespace==o['owner'],'owner namespace');policy=policy_load(o['policy']);require(type(p['pages'])is list and len(p['pages'])<=16384,'bounded page list')
    pages=tuple(page_load(owner,row,policy)for row in p['pages']);b=bootstrap(owner,policy,o['cap'],pages,p['epoch'],p['generation'],p['directory'])
    if o['pending'] is not None:
        ops=tuple(op_load(x)for x in q['operations']);proofs=tuple(operation_proof(x,owner)for x in ops);require(encode(proofs)==encode(q['proofs']),'pending receipt mismatch');d=b.commit(b.prepare(b.issued,ops));b._pending_operations=proofs;require(encode(d.affected)==encode(q['affected']),'pending address mismatch')
    require(b._state()==(o['epoch'],o['generation'],o['directory'])and owner.dumps()==encode(source),'restored source or generation mismatch');return b
