"""One persistent source journal and one exact shared M (current or retired).
Actual pending transition semantic proof recreated via common source CAS.
Current checkpoint does not serialize process-local previous Transition.
"""
import struct
from types import MappingProxyType
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode,require
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap as atlas_bootstrap
from ..purple_hkb_persistent_atlas_jan01.guard import PersistentGuard
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from ..purple_hkb_persistent_sole_jan01.gate import initial_descriptors
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_shared_basis_jan01.gate import Issued,verify
from ..purple_shared_basis_jan01.codec import GeometryCache
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_concrete_shared_body_jan01.checkpoint import parse_memory,policy_from,h,LIMIT
from ..purple_concrete_shared_body_jan01.body import op_proofs
from .gate import PersistentSharedGate,combined_cost
from .body import Body,valid_gate
VERSION='hkb.persistent-shared-checkpoint.v1'
def transition_wire(d):
    require(type(d)is Transition and d.current(),'actual current transition')
    return dict(prior_root=d.prior_root.hex(),prior_epoch=d.prior_epoch,prior_journal_len=d.prior_journal_len,current_root=d.current_root.hex(),current_epoch=d.current_epoch,current_journal_len=d.current_journal_len,journal_digest=d.journal_digest,events=d.events,writes=d.writes)
def cap_params(g):
    if g.policy.carrier=='geo':return dict(budget=g.cache.budget,pair_budget=g.cache.pairs.budget,work=g.cache.work)
    return dict(budget=0,pair_budget=0,work=g.cache.work)
def export(body):
    require(type(body)is Body and valid_gate(body.gate),'trusted persistent body')
    g=body.gate;x=g.issued;d=g.pending;s=body.state();source=g.owner.dumps();mem=x.memory.wire()
    transition=transition_wire(g.transition)if d else None
    if d:require(transition['prior_epoch']==x.epoch and transition['current_epoch']==d.epoch and len(body._pending_operations)==d.metrics['writes'],'pending exact transition or unjournaled replay')
    header=dict(version=VERSION,state=s['status'],owner=s['owner'],epoch=s['epoch'],source_root=s['source_directory'],atlas_root=s['atlas_root'],generation=s['generation'],old_epoch=x.epoch,old_source=x.source_seal,old_atlas=transition['prior_root']if d else s['atlas_root'],old_generation=x.generation,old_actions=len(g.owner._journal)-(d.metrics['writes']if d else 0),pending_affected=d.affected if d else (),pending_operations=body._pending_operations if d else (),transition=transition,source_sha=h(source),m_sha=h(mem),policy=g.policy.wire(),combined_budget=g.combined_budget,cache=cap_params(g),certificate_cap=body.adapter.certificate_cap,work_cap=body.adapter.work_cap,repack_work_cap=body.repack_work_cap,share_metadata=g.owner._atlas._share_metadata,tape=body.tape is not None)
    raw=encode(header);require(len(raw)+len(source)+len(mem)+12<=LIMIT,'checkpoint cap')
    return struct.pack('<III',len(raw),len(source),len(mem))+raw+source+mem
def restore_gate(owner,policy,m,root_pin,combined_budget,cache):
    require(type(owner)is KnowledgeBody and type(owner._atlas)is PersistentAtlas and m.owner is owner and m.policy==policy and m.current()and all(p in owner.roles for p in policy.predicates),'foreign M source')
    require(atlas_bootstrap(owner).seal==owner._atlas._state.seal,'incomplete immutable source')
    inc=Incidence(owner);expected,n=initial_descriptors(owner,policy);root,_=apply(None,expected);require(seal(root)==root_pin,'checkpoint source root')
    pins,v=verify(m,root,len(expected),cache);require(combined_cost(m,inc,root)['combined']<=combined_budget,'checkpoint combined cap')
    g=PersistentSharedGate.__new__(PersistentSharedGate);g.owner=owner;g.policy=policy;g.predicates=policy.predicates;g.combined_budget=combined_budget;g.cache=cache;g.incidence=inc;g.guard=PersistentGuard(owner);g._source_root=root;g._serial=0;g.plan=None;g.pending=None;g._page_pins=pins;g.transition=None
    g.issued=Issued(g,m,m.epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(dict(v,checkpoint_fact_reads=n)));require(g.issued.current(),'restored source changed');return g
def restore(blob,expected_sha):
    require(type(blob)is bytes and 12<len(blob)<=LIMIT and type(expected_sha)is str and len(expected_sha)==64 and h(blob)==expected_sha,'trusted checkpoint digest mismatch')
    hl,sl,ml=struct.unpack('<III',blob[:12]);require(0<hl<=1<<20 and 0<sl<=16<<20 and 0<ml<=LIMIT and 12+hl+sl+ml==len(blob),'checkpoint framing')
    raw=blob[12:12+hl];source=blob[12+hl:12+hl+sl];mb=blob[-ml:];x=decode(raw,1<<20)
    require(type(x)is dict and set(x)==set('version state owner epoch source_root atlas_root generation old_epoch old_source old_atlas old_generation old_actions pending_affected pending_operations transition source_sha m_sha policy combined_budget cache certificate_cap work_cap repack_work_cap share_metadata tape'.split())and encode(x)==raw and x['version']==VERSION and x['state']in('current','pending')and type(x['share_metadata'])is bool and type(x['tape'])is bool,'checkpoint schema')
    require(h(source)==x['source_sha']and h(mb)==x['m_sha'],'checkpoint section digest');policy=policy_from(x['policy']);require(policy.lattice_bits==40,'trusted lattice only')
    cap=x['combined_budget'];cp=x['cache'];require(type(cap)is int and 0<cap<=2**31 and type(cp)is dict and set(cp)=={'budget','pair_budget','work'}and all(type(v)is int for v in cp.values())and 0<=cp['pair_budget']<=cp['budget']<=2<<20 and 0<cp['work']<=32<<20,'checkpoint resource policy')
    require(type(x['certificate_cap'])is int and 0<x['certificate_cap']<=1<<20 and cp['budget']+x['certificate_cap']<=2<<20 and type(x['work_cap'])is int and 0<x['work_cap']<=32<<20 and type(x['repack_work_cap'])is int and 0<x['repack_work_cap']<=64<<20,'checkpoint work cap')
    journal=decode(source,16<<20);require(type(journal)is dict and type(journal.get('actions'))is list,'source journal schema');actions=journal['actions'];n=x['old_actions'];require(type(n)is int and 0<=n<=len(actions),'checkpoint action boundary')
    if x['state']=='current':require(n==len(actions)and x['epoch']==x['old_epoch']and x['source_root']==x['old_source']and x['atlas_root']==x['old_atlas']and x['generation']==x['old_generation']and x['pending_affected']==[]and x['pending_operations']==[]and x['transition']is None,'current checkpoint boundary')
    else:require(0<len(actions)-n<=64 and x['generation']is None and x['epoch']>x['old_epoch']and type(x['transition'])is dict,'pending checkpoint boundary')
    prior_raw=source if n==len(actions)else encode(dict(journal,actions=actions[:n]));owner=KnowledgeBody.loads(prior_raw);require(owner.dumps()==prior_raw and owner._owner.namespace==x['owner']and owner._atlas.epoch==x['old_epoch'],'checkpoint source replay')
    PersistentAtlas.attach(owner,share_metadata=x['share_metadata']);require(owner._atlas._state.seal.hex()==x['old_atlas'],'checkpoint prior Atlas root')
    m=parse_memory(mb,owner,policy);require(m.epoch==x['old_epoch']and m.generation==x['old_generation'],'checkpoint M pin')
    cache=IntegerCache(cp['budget'],cp['pair_budget'],cp['work'])if policy.carrier=='geo'else GeometryCache(0,cp['work'])
    g=restore_gate(owner,policy,m,x['old_source'],cap,cache)
    body=Body(g,cert_cap=x['certificate_cap'],work_cap=x['work_cap'],repack_work_cap=x['repack_work_cap'],tape=x['tape'])
    if x['state']=='pending':
        ops=[]
        for op,data in actions[n:]:
            if op=='write':
                r=data['revision'];ops.append(Write(encode(data),r-1 if r else None))
            else:require(op=='revoke','checkpoint action');ops.append(Revoke(tuple(data)))
        ops=tuple(ops);proofs=op_proofs(owner,ops);require(encode(proofs)==encode(x['pending_operations']),'pending operation proof mismatch');d=g.commit(g.prepare(g.issued,ops));body._pending_operations=proofs;body.consume()
        require(d.epoch==x['epoch']and d.source_seal==x['source_root']and tuple(tuple(k)for k in x['pending_affected'])==d.affected and owner.dumps()==source and not g.issued.current()and encode(transition_wire(g.transition))==encode(x['transition']),'pending checkpoint suffix mismatch')
    require(owner.dumps()==source and owner._atlas.epoch==x['epoch']and owner._atlas._state.seal.hex()==x['atlas_root'],'checkpoint final source')
    require(body.state()==dict(owner=x['owner'],epoch=x['epoch'],generation=x['generation'],source_directory=x['source_root'],atlas_root=x['atlas_root'],status=x['state']),'checkpoint final state mismatch')
    require(export(body)==blob,'noncanonical checkpoint replay');return body
