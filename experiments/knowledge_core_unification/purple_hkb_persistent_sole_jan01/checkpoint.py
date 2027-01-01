"""Exact persistent source/sole M checkpoint using canonical trusted journal.
No raw M, no cold page planner, complete source and numerical proof checks.
External digest selects version, not authentication or automatic freshness.
"""
from types import MappingProxyType
from ..hkb.contract import encode,decode,keys,require
from ..hkb.body import KnowledgeBody
from ..purple_hkb_checkpoint_jan01.checkpoint import LIMIT,digest,hexsha,operation_proof,op_wire,op_load,Capture
from ..purple_hkb_sole_checkpoint_jan01.checkpoint import page_load,page_wire,policy_load
from ..purple_compact_sole_jan01.carrier import CompactM
from ..purple_compact_sole_jan01.gate import CompactIssued,verify
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap as atlas_bootstrap
from ..purple_hkb_persistent_atlas_jan01.guard import PersistentGuard
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from .gate import PersistentCompactGate,initial_descriptors,combined_cost
SCHEMA='hkb.persistent-sole-checkpoint.v1'

def bootstrap(owner,policy,cap,pages,epoch,generation,directory):
    require(type(owner)is KnowledgeBody and type(owner._atlas)is PersistentAtlas and type(cap)is int and 0<cap<=2**31 and epoch==owner._atlas.epoch and all(p in owner.roles for p in policy.predicates),'same immutable owner policy/budget')
    require(atlas_bootstrap(owner).seal==owner._atlas._state.seal,'incomplete persistent source')
    inc=Incidence(owner);expected,reads=initial_descriptors(owner,policy);root,n=apply(None,expected)
    m=CompactM.assemble(owner,policy,epoch,pages);require(m.generation==generation and seal(root)==directory,'exact memory/source pin')
    pins,metrics=verify(m,root,len(expected));cost=combined_cost(m,inc,root);require(cost['combined']<=cap and owner._atlas.epoch==epoch,'initial budget or concurrent source')
    b=object.__new__(PersistentCompactGate);b.owner=owner;b.predicates=policy.predicates;b.policy=policy;b.combined_budget=cap;b.incidence=inc;b.guard=PersistentGuard(owner)
    b._source_root=root;b._serial=0;b.plan=None;b.pending=None;b._page_pins=pins;b._pending_operations=();b.transition=None
    b.issued=CompactIssued(b,m,epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**inc.metrics)))
    require(b.issued.current(),'restored persistent compact source changed');return b

def capture(body,*,pending_operations=()):
    require(type(body)is PersistentCompactGate and type(pending_operations)is tuple,'exact sole carrier');state=body._state();m=body.issued.memory
    require(body.plan is None and m.content_current(),'prepared/corrupt carrier');source=decode(body.owner.dumps(),16<<20);prev=source;pending=None
    if body.pending is not None:
        d=body.pending;require(0<len(pending_operations)<=64 and tuple(operation_proof(o,body.owner)for o in pending_operations)==body._pending_operations,'exact pending input batch required')
        n=d.metrics['writes'];require(type(n)is int and 0<=n<=len(source['actions']),'pending journal length');prev=source|{'actions':source['actions'][:-n]if n else source['actions']}
        pending=dict(operations=[op_wire(x)for x in pending_operations],proofs=body._pending_operations,affected=d.affected)
    else:require(not pending_operations and body.issued.current(),'current sole issuance')
    atlas_root=body.owner._atlas._state.seal.hex();prior_atlas=atlas_bootstrap(KnowledgeBody.loads(encode(prev))).seal.hex() if pending is not None else atlas_root
    o=dict(version=SCHEMA,atlas_root=atlas_root,share_metadata=body.owner._atlas._share_metadata,epoch=state[0],generation=state[1],directory=state[2],owner=body.owner._owner.namespace,journal=source,cap=body.combined_budget,policy=m.policy.wire(),prior=dict(atlas_root=prior_atlas,epoch=m.epoch,generation=m.generation,directory=seal(body.issued.root),journal_sha256=digest(encode(prev)),pages=[page_wire(p)for p in m.pages]),pending=pending)
    raw=encode(o);require(len(raw)<=LIMIT and body._state()==state and body.owner.dumps()==encode(source) and body.issued.memory is m and body.plan is None and body.owner._atlas._state.seal.hex()==atlas_root,'capture bound/state changed')
    if pending is not None:restore(raw,expected_sha256=digest(raw))
    return Capture(raw,digest(raw),state[0],pending is not None)

def restore(raw,*,expected_sha256):
    require(hexsha(expected_sha256) and type(raw)is bytes and 0<len(raw)<=LIMIT and digest(raw)==expected_sha256,'trusted checkpoint pin mismatch')
    o=decode(raw,LIMIT);keys(o,'version atlas_root share_metadata epoch generation directory owner journal cap policy prior pending');require(o['version']==SCHEMA and encode(o)==raw and type(o['epoch'])is int and hexsha(o['directory']) and hexsha(o['atlas_root']) and type(o['share_metadata'])is bool,'checkpoint schema')
    p=o['prior'];keys(p,'atlas_root epoch generation directory journal_sha256 pages');require(type(p['epoch'])is int and hexsha(p['generation']) and hexsha(p['directory'])and hexsha(p['journal_sha256'])and hexsha(p['atlas_root']),'prior seal');source=o['journal'];require(type(source)is dict and type(source.get('actions'))is list,'source journal')
    if o['pending'] is None:jp=source;require(o['epoch']==p['epoch'] and o['generation']==p['generation'],'live state')
    else:
        q=o['pending'];keys(q,'operations proofs affected');require(type(q['operations'])is list and 0<len(q['operations'])<=64 and o['generation'] is None,'pending state');n=o['epoch']-p['epoch'];require(0<=n<=len(source['actions']),'pending delta');jp=source|{'actions':source['actions'][:-n]if n else source['actions']}
    journal=encode(jp);require(digest(journal)==p['journal_sha256'],'prior journal changed');owner=KnowledgeBody.loads(journal);require(owner._owner.namespace==o['owner'],'owner namespace');PersistentAtlas.attach(owner,share_metadata=o['share_metadata']);require(owner._atlas._state.seal.hex()==p['atlas_root'],'prior persistent source root');policy=policy_load(o['policy']);require(type(p['pages'])is list and len(p['pages'])<=16384,'bounded page list')
    pages=tuple(page_load(owner,row,policy)for row in p['pages']);b=bootstrap(owner,policy,o['cap'],pages,p['epoch'],p['generation'],p['directory'])
    if o['pending'] is not None:
        ops=tuple(op_load(x)for x in q['operations']);proofs=tuple(operation_proof(x,owner)for x in ops);require(encode(proofs)==encode(q['proofs']),'pending receipt mismatch');d=b.commit(b.prepare(b.issued,ops));b._pending_operations=proofs;require(encode(d.affected)==encode(q['affected']),'pending address mismatch')
    require(b._state()==(o['epoch'],o['generation'],o['directory'])and owner.dumps()==encode(source)and owner._atlas._state.seal.hex()==o['atlas_root'],'restored source or generation mismatch');return b
