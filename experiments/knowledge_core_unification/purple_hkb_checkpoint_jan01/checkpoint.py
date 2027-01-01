"""Detached exact HKB checkpoint, source journal + issued numeric M.

Caller retains trusted checkpoint SHA outside this transport. It is not a
signature, freshness oracle, native snapshot or observation authorization.
Recovery replays the source journal, revalidates every slot and every value,
and for pending writes reproduces the source commit without blessing old M.
"""
from base64 import b64encode,b64decode
from hashlib import sha256
from dataclasses import dataclass
from ..hkb.contract import encode,decode,require,keys,name,Observation
from ..hkb.body import KnowledgeBody
from ..hkb.superposition import Memory,Page,Slot
from ..hkb.hybrid_pages import HybridMemory,HybridPage
from ..hkb.budget_pages import BudgetMemory
from ..purple_hkb_complete_issuance_jan01.complete import _blocks
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_hkb_public_interface_jan01.interface import BodyInterface

LIMIT=64<<20
SCHEMA='hkb.issued-checkpoint.v1'

def digest(raw):return sha256(raw).hexdigest()
def hexsha(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)
def tup(v):return tuple(tup(x) for x in v) if type(v)is list else v

def policy(m):
    p=dict(predicates=m.predicates,seed=m.seed)
    if type(m)is Memory:return p|dict(codec='stock',width=m.width)
    if type(m)is HybridMemory:return p|dict(codec='hybrid',width=m.width,load_fraction=m.load_fraction,geometry_mode=m.geometry_mode)
    require(type(m)is BudgetMemory,'unsupported memory policy')
    return p|dict(codec='budget',budget=m.budget,optimize=m.optimize)

def page_wire(p):
    return dict(mode='stock' if type(p)is Page else p.mode,slots=[(s.key,hex(s.mask),s.proof) for s in p.slots],signal=b64encode(p.signal).decode('ascii'))

def page_load(p,policy):
    keys(p,'mode slots signal');mode=p['mode'];ss=p['slots'];signal=p['signal']
    require(type(ss)is list and 0<len(ss)<=128 and type(signal)is str and len(signal)<=5464,'bounded page')
    slots=[]
    for row in ss:
        require(type(row)is list and len(row)==3,'slot wire');k,mask,proof=row
        require(type(k)is list and len(k)==7 and type(k[2])is int and all(type(k[i])is str for i in (0,1,3,4,5,6)) and type(mask)is str and 0<len(mask)<=18 and hexsha(proof),'slot metadata')
        n=int(mask,16);require(hex(n)==mask and 0<n<1<<64,'slot mask');slots.append(Slot(tuple(k),n,proof))
    b=b64decode(signal,validate=True);require(b64encode(b).decode('ascii')==signal,'noncanonical signal')
    require(len(b) in (2048,4096),'page dimensions')
    if policy['codec']=='stock':
        require(mode=='stock' and len(b)==policy['width']*8,'stock policy');return Page(tuple(slots),b)
    require(mode in ('hybrid','bound') and (policy['codec']=='budget' or len(b)==policy['width']*8),'hybrid policy')
    return HybridPage(tuple(slots),b,mode)

def memory_load(owner,p,epoch,generation,pages):
    require(type(p)is dict and type(epoch)is int and epoch==owner._atlas.epoch and hexsha(generation),'prior generation')
    typ=p.get('codec');common='codec predicates seed '
    keys(p,common+({'stock':'width','hybrid':'width load_fraction geometry_mode','budget':'budget optimize'}.get(typ,'unsupported')))
    predicates=p['predicates'];seed=p['seed']
    require(type(predicates)is list and 0<len(predicates)<=32 and predicates==sorted(set(predicates)) and all(name(x) in owner.roles for x in predicates) and type(seed)is int and 0<=seed<2**32,'memory policy')
    predicates=tuple(predicates)
    if typ in ('stock','hybrid'):require(type(p['width'])is int and p['width'] in (256,512),'memory width')
    if typ=='hybrid':require(type(p['load_fraction'])is float and .25<=p['load_fraction']<=.95 and p['geometry_mode'] in ('hybrid','bound'),'hybrid policy')
    if typ=='budget':require(type(p['budget'])is int and 0<p['budget']<=2**31 and p['optimize'] in ('latency','memory'),'budget policy')
    require(type(pages)is list and len(pages)<=16384,'bounded page count');blocks=tuple(page_load(x,p) for x in pages)
    require(len({s.key for b in blocks for s in b.slots})==sum(len(b.slots) for b in blocks),'duplicate address')
    if typ=='stock':m=Memory(owner,predicates,p['width'],seed,epoch,blocks,generation)
    elif typ=='hybrid':m=HybridMemory(owner,predicates,p['width'],seed,epoch,blocks,generation,p['load_fraction'],p['geometry_mode'])
    else:m=BudgetMemory(owner,predicates,seed,p['budget'],epoch,blocks,generation,p['optimize'])
    require(m.content_current(),'damaged generation bytes')
    b=BodyInterface(m,owner) # full complete issuance, not just self-hash
    if typ!='stock':object.__setattr__(m,'_validated_generation',m.generation)
    require(b.gate.issued.current(),'restored generation not current')
    return b

def operation_proof(op,owner):
    if type(op)is Write:
        row=Observation.parse(op.packet,owner.parameters)
        return ('write',row.source,row.revision,row.group,digest(op.packet),op.expected_prior)
    require(type(op)is Revoke,'typed pending operation');return ('revoke',op.receipt)

def op_wire(o):
    if type(o)is Write:return ['write',b64encode(o.packet).decode('ascii'),o.expected_prior]
    return ['revoke',o.receipt]

def op_load(o):
    require(type(o)is list and len(o) in (2,3),'pending operation wire')
    if o[0]=='write':
        require(len(o)==3 and type(o[1])is str and len(o[1])<=1<<20 and (o[2] is None or type(o[2])is int),'pending write wire')
        p=b64decode(o[1],validate=True);require(b64encode(p).decode('ascii')==o[1],'pending packet encoding');return Write(p,o[2])
    require(o[0]=='revoke' and len(o)==2 and type(o[1])is list,'pending revoke wire');return Revoke(tuple(o[1]))

@dataclass(frozen=True)
class Capture:
    raw:bytes
    sha256:str
    epoch:int
    pending:bool


def capture(body,*,pending_operations=()):
    require(type(body)is BodyInterface and type(pending_operations)is tuple,'typed body and operation batch')
    body._source_ready();g=body.gate;state=body._state();m=g.issued.memory
    require(g.plan is None and m.content_current(),'prepared or corrupt state')
    source=decode(body.owner.dumps(),16<<20);prev=source;pending=None
    if g.pending is not None:
        d=g.pending;require(0<len(pending_operations)<=64 and tuple(operation_proof(o,body.owner) for o in pending_operations)==body._pending_operations,'exact pending input batch required')
        n=d.metrics['writes'];require(type(n)is int and 0<=n<=len(source['actions']),'pending journal length')
        prev=source|{'actions':source['actions'][:-n] if n else source['actions']}
        pending=dict(operations=[op_wire(o) for o in pending_operations],proofs=body._pending_operations,affected=d.affected)
    else:require(not pending_operations and g.issued.current(),'stale issued memory')
    obj=dict(version=SCHEMA,owner=body._namespace(),epoch=state[0],generation=state[1],directory=state[2],journal=source,
             prior=dict(epoch=m.epoch,generation=m.generation,directory=seal(g.issued.root),journal_sha256=digest(encode(prev)),policy=policy(m),pages=[page_wire(p) for p in _blocks(m)]),pending=pending)
    raw=encode(obj);require(len(raw)<=LIMIT,'checkpoint too large')
    body._source_ready();require(body._state()==state and body.owner.dumps()==encode(source) and g.issued.memory is m and g.plan is None,'state changed during capture')
    # Pending state is only captured when exact replay reproduces its journal,
    # previous M, current source directory and evidence. No implicit resume.
    if pending is not None:restore(raw,expected_sha256=digest(raw))
    return Capture(raw,digest(raw),state[0],pending is not None)


def restore(raw,*,expected_sha256):
    require(hexsha(expected_sha256) and type(raw)is bytes and 0<len(raw)<=LIMIT and digest(raw)==expected_sha256,'trusted checkpoint pin mismatch')
    o=decode(raw,LIMIT);keys(o,'version owner epoch generation directory journal prior pending')
    require(encode(o)==raw and o['version']==SCHEMA and hexsha(o['directory']) and type(o['epoch'])is int,'checkpoint schema')
    p=o['prior'];keys(p,'epoch generation directory journal_sha256 policy pages');require(hexsha(p['directory']) and hexsha(p['journal_sha256']),'prior seal')
    source=o['journal'];require(type(source)is dict and type(source.get('actions'))is list,'source journal')
    if o['pending'] is None:jp=source;require(o['epoch']==p['epoch'] and o['generation']==p['generation'],'live checkpoint state')
    else:
        q=o['pending'];keys(q,'operations proofs affected');require(type(q['operations'])is list and 0<len(q['operations'])<=64 and o['generation'] is None and type(p['epoch'])is int,'pending checkpoint state')
        n=o['epoch']-p['epoch'];require(0<=n<=len(source['actions']),'pending epoch delta');jp=source|{'actions':source['actions'][:-n] if n else source['actions']}
    journal=encode(jp);require(digest(journal)==p['journal_sha256'],'prior source journal changed')
    owner=KnowledgeBody.loads(journal);require(owner._owner.namespace==o['owner'],'source namespace')
    body=memory_load(owner,p['policy'],p['epoch'],p['generation'],p['pages']);g=body.gate
    require(seal(g.issued.root)==p['directory'],'prior source completeness')
    if o['pending'] is not None:
        ops=tuple(op_load(x) for x in q['operations']);proofs=tuple(operation_proof(op,owner) for op in ops)
        require(encode(proofs)==encode(q['proofs']),'pending receipt mismatch')
        d=g.commit(g.prepare(g.issued,ops));body._pending_operations=proofs
        require(encode(d.affected)==encode(q['affected']),'pending address mismatch')
    require(body._state()==(o['epoch'],o['generation'],o['directory']) and owner.dumps()==encode(source),'restored source or generation mismatch')
    return body
