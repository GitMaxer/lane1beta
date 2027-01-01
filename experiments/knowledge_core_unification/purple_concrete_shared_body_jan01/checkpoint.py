"""Exact binary checkpoint of canonical source journal + one numeric M.
Requires trusted expected SHA; full source proof verification on restore.
Pending restores prior journal prefix then actual committed suffix CAS.
"""
import struct
from hashlib import sha256
from types import MappingProxyType
from ..hkb.contract import encode,decode,require
from ..hkb.body import KnowledgeBody
from ..hkb.superposition import Slot
from ..purple_hkb_delta_issuance_jan01.issuance import Incidence,Pending,Write,Revoke
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal
from ..purple_compact_sole_jan01.carrier import valid_slot
from ..purple_compact_sole_jan01.gate import initial_descriptors
from ..purple_shared_basis_jan01.codec import Policy,Page,Memory,GeometryCache,valid_dictionary
from ..purple_shared_basis_jan01.gate import SharedGate,Issued,verify,cost
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_integer_residual_jan01.fast_gate import FastIntegerGate
from .body import ConcreteBody,valid_gate,op_proofs
VERSION='hkb.concrete-shared-checkpoint.v1'
LIMIT=32<<20
def h(b):return sha256(b).hexdigest()
def policy_from(w):
    require(type(w)is list and len(w)==8,'checkpoint codec policy');p,seed,carrier,shared,max_entries,min_anchors,max_facets,bits=w
    require(type(p)is list,'predicates');return Policy(tuple(p),seed,carrier,shared,max_entries,min_anchors,max_facets,bits)
def parse_memory(blob,owner,policy):
    require(type(blob)is bytes and 4+1+72<=len(blob)<=LIMIT,'bounded M wire')
    off=0
    def take(n):
        nonlocal off
        require(type(n)is int and n>=0 and off+n<=len(blob),'truncated M wire');r=blob[off:off+n];off+=n;return r
    hl=struct.unpack('<I',take(4))[0];require(0<hl<=8<<20,'M header budget')
    raw=take(hl);header=decode(raw,8<<20);require(type(header)is list and len(header)==3 and encode(header)==raw and policy_from(header[0])==policy and header[1]==[]and type(header[2])is list and len(header[2])<=4096,'canonical M header')
    count=take(1)[0];require(count<=policy.max_entries,'dictionary count')
    d=tuple((v[0],tuple(v[1:]))for v in (struct.unpack('<B3d',take(25))for _ in range(count)));require(valid_dictionary(d,policy),'invalid template table')
    pages=[]
    for row in header[2]:
        require(type(row)is list and len(row)==4,'page header')
        w,mode,ps,ss=row;require(type(ss)is list and 1<=len(ss)<=16 and type(ps)is str and len(ps)==64,'page slot envelope')
        slots=[]
        for s in ss:
            require(type(s)is list and len(s)==3 and type(s[0])is list and type(s[1])is str,'slot envelope')
            mask=int(s[1],16);slot=Slot(tuple(s[0]),mask,s[2]);require(hex(mask)==s[1]and valid_slot(slot),'invalid slot');slots.append(slot)
        ml,pl=struct.unpack('<II',take(8));require(ml<=4096 and pl<=16*512+256,'page payload bounds')
        p=Page(tuple(slots),w,mode,take(ml),take(pl),ps);require(p.valid(policy,d),'invalid page codec/pin');pages.append(p)
    generation=take(64).decode('ascii');epoch=struct.unpack('<Q',take(8))[0];require(off==len(blob),'trailing M wire')
    m=Memory.assemble(owner,policy,epoch,d,tuple(pages));require(m.generation==generation and m.wire()==blob,'M generation/framing mismatch');return m
def cache_params(g):
    if type(g)is FastIntegerGate:return dict(budget=g.cache.budget,pair_budget=g.cache.pairs.budget,work=g.cache.work)
    return dict(budget=0,pair_budget=0,work=g.cache.work)
def export(body):
    require(type(body)is ConcreteBody and valid_gate(body.gate),'trusted concrete body')
    g=body.gate;x=g.issued;d=g.pending;s=body.state();source=g.owner.dumps();mem=x.memory.wire()
    header=dict(version=VERSION,state=s['status'],owner=s['owner'],epoch=s['epoch'],source_root=s['source_directory'],generation=s['generation'],old_epoch=x.epoch,old_source=x.source_seal,old_generation=x.generation,old_actions=len(g.owner._journal)-(d.metrics['writes']if d else 0),pending_affected=d.affected if d else (),pending_operations=body._pending_operations if d else (),source_sha=h(source),m_sha=h(mem),policy=g.policy.wire(),combined_budget=g.combined_budget,cache=cache_params(g),certificate_cap=body.adapter.certificate_cap,work_cap=body.adapter.work_cap,repack_work_cap=body.repack_work_cap)
    require(not d or len(body._pending_operations)==d.metrics['writes'],'pending checkpoint excludes unjournaled replay operations');raw=encode(header);require(len(raw)+len(source)+len(mem)+12<=LIMIT,'checkpoint cap')
    return struct.pack('<III',len(raw),len(source),len(mem))+raw+source+mem
def restore_gate(owner,policy,m,root_pin,combined_budget,cache):
    # All source/codec validation BEFORE installing new exclusive guard.
    require(type(owner)is KnowledgeBody and m.owner is owner and m.policy==policy and m.current()and all(p in owner.roles for p in policy.predicates),'foreign M source')
    inc=Incidence(owner);expected,n=initial_descriptors(owner,inc,policy);root,_=apply(None,expected);require(seal(root)==root_pin,'checkpoint source root')
    pins,v=verify(m,root,len(expected),cache)
    require(cost(m,inc,root)['combined']<=combined_budget,'checkpoint combined cap')
    cls=FastIntegerGate if policy.carrier=='geo'else SharedGate
    g=cls.__new__(cls);g.owner=owner;g.policy=policy;g.predicates=policy.predicates;g.combined_budget=combined_budget;g.cache=cache;g.incidence=inc;g.guard=OwnerGuard(owner);g._source_root=root;g._serial=0;g.plan=None;g.pending=None;g._page_pins=pins
    g.issued=Issued(g,m,m.epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(dict(v,checkpoint_fact_reads=n)));require(g.issued.current(),'restored source changed');return g
def restore(blob,expected_sha):
    require(type(blob)is bytes and 12<len(blob)<=LIMIT and type(expected_sha)is str and len(expected_sha)==64 and h(blob)==expected_sha,'trusted checkpoint digest mismatch')
    hl,sl,ml=struct.unpack('<III',blob[:12]);require(0<hl<=1<<20 and 0<sl<=16<<20 and 0<ml<=LIMIT and 12+hl+sl+ml==len(blob),'checkpoint framing')
    raw=blob[12:12+hl];source=blob[12+hl:12+hl+sl];mb=blob[-ml:];x=decode(raw,1<<20)
    require(type(x)is dict and set(x)==set('version state owner epoch source_root generation old_epoch old_source old_generation old_actions pending_affected pending_operations source_sha m_sha policy combined_budget cache certificate_cap work_cap repack_work_cap'.split())and encode(x)==raw and x['version']==VERSION and x['state']in('current','pending'),'checkpoint schema')
    require(h(source)==x['source_sha']and h(mb)==x['m_sha'],'checkpoint section digest')
    policy=policy_from(x['policy']);require(policy.lattice_bits==40,'trusted lattice only')
    cap=x['combined_budget'];cp=x['cache'];require(type(cap)is int and 0<cap<=2**31 and type(cp)is dict and set(cp)=={'budget','pair_budget','work'}and all(type(v)is int for v in cp.values())and 0<=cp['pair_budget']<=cp['budget']<=2<<20 and 0<cp['work']<=32<<20,'checkpoint resource policy')
    require(type(x['certificate_cap'])is int and 0<x['certificate_cap']<=1<<20 and cp['budget']+x['certificate_cap']<=2<<20 and type(x['work_cap'])is int and 0<x['work_cap']<=32<<20 and type(x['repack_work_cap'])is int and 0<x['repack_work_cap']<=64<<20,'checkpoint work cap')
    journal=decode(source,16<<20);require(type(journal)is dict and type(journal.get('actions'))is list,'source journal schema');actions=journal['actions'];n=x['old_actions'];require(type(n)is int and 0<=n<=len(actions),'checkpoint action boundary')
    if x['state']=='current':require(n==len(actions)and x['epoch']==x['old_epoch']and x['source_root']==x['old_source']and x['generation']==x['old_generation']and x['pending_affected']==[]and x['pending_operations']==[],'current checkpoint boundary')
    else:require(0<len(actions)-n<=64 and x['generation']is None and x['epoch']>x['old_epoch'],'pending checkpoint boundary')
    prior_raw=source if n==len(actions)else encode(dict(journal,actions=actions[:n]));owner=KnowledgeBody.loads(prior_raw)
    require(owner.dumps()==prior_raw and owner._owner.namespace==x['owner']and owner._atlas.epoch==x['old_epoch'],'checkpoint source replay')
    m=parse_memory(mb,owner,policy);require(m.epoch==x['old_epoch']and m.generation==x['old_generation'],'checkpoint M pin')
    cache=IntegerCache(cp['budget'],cp['pair_budget'],cp['work'])if policy.carrier=='geo'else GeometryCache(0,cp['work'])
    g=restore_gate(owner,policy,m,x['old_source'],cap,cache);pending_proofs=()
    if x['state']=='pending':
        ops=[]
        for op,data in actions[n:]:
            if op=='write':
                r=data['revision'];ops.append(Write(encode(data),r-1 if r else None))
            else:
                require(op=='revoke','checkpoint action');ops.append(Revoke(tuple(data)))
        ops=tuple(ops);pending_proofs=op_proofs(owner,ops);require(encode(pending_proofs)==encode(x['pending_operations']),'pending operation proof mismatch');d=g.commit(g.prepare(g.issued,ops))
        require(d.epoch==x['epoch']and d.source_seal==x['source_root']and tuple(tuple(k)for k in x['pending_affected'])==d.affected and owner.dumps()==source and not g.issued.current(),'pending checkpoint suffix mismatch')
    require(owner.dumps()==source and owner._atlas.epoch==x['epoch'],'checkpoint final source')
    body=ConcreteBody(g,cert_cap=x['certificate_cap'],work_cap=x['work_cap'],repack_work_cap=x['repack_work_cap'],pending_proofs=pending_proofs)
    require(body.state()==dict(owner=x['owner'],epoch=x['epoch'],generation=x['generation'],source_directory=x['source_root'],status=x['state']),'checkpoint final state mismatch')
    require(export(body)==blob,'noncanonical checkpoint replay')
    return body
