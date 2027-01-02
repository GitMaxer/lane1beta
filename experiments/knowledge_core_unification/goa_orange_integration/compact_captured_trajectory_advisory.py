"""Lossless conditional transport for the N57 current captured advisory.

A compact receipt is not a standalone current source receipt. Exact supplied
Frame inventory or an explicit fresh local HKB capture is required; the
entire current proof still reissues. No cached/authorized source assumption.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.contract import encode,decode
from ..hkb.body import KnowledgeBody
from .reported_trajectory_advisory import CAPTURED_VERSION,issue_captured_reported_trajectory_advisory,_pins,_require

VERSION='goa.compact-captured-trajectory-advisory.v1'
INVENTORY_VERSION='goa.captured-trajectory-shared-frames.v1'
MAX_WIRE=8<<20
MAX_PINS=16384

def _sha(w):return sha256(w).hexdigest()
def _bounded(w):
    _require(type(w)is bytes and 1<=len(w)<=MAX_WIRE,'bounded compact trajectory transport')
    return w
def _canonical(w):
    obj=decode(_bounded(w),MAX_WIRE);_require(type(obj)is dict and encode(obj)==w,'noncanonical compact trajectory transport')
    return obj

def _map_pins(doc,f):
    """Only explicit existing source receipt fields; no generic shape alias."""
    for e in doc['endpoints']:
        r=e['receipt']
        if r is not None:
            r['all_pins']=f(r['all_pins'])
            for g in r['groups']:g['pins']=f(g['pins'])
        bad=e['refused_frame']
        if bad is not None:bad['pins']=f(bad['pins'])
    for p in doc['trajectories']:
        for group in p['common_source_pins']:
            for z in group[1]:z[1]=f(z[1])
        for edge in (*p['independent_edges'],p['direct_endpoints']):
            for group in edge['source_pins']:
                group[1]=f(group[1]);group[2]=f(group[2])

@dataclass(frozen=True)
class CompactCapturedTrajectoryTransport:
    wire:bytes
    inventory_wire:bytes
    full_wire_sha:str
    full_wire_bytes:int
    inventory_sha:str
    conditional_replay_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def pack_captured_trajectory_transport(full_wire):
    """Pure lossless encoding of a captured advisory, not live qualification."""
    doc=_canonical(full_wire);_require(doc.get('version')==CAPTURED_VERSION,'only captured trajectory source advisory can be packed')
    _require(doc.get('source_acquisition')=='single_captured_stock_read'and doc.get('independent_source_reread')is False and
        doc.get('source_authenticated')is False and doc.get('execution_permitted')is False,'unexpected captured trajectory source authority')
    pset=set()
    def collect(v):
        pins=_pins(v);pset.update(pins);_require(len(pset)<=MAX_PINS,'bounded compact source-pin table')
        return v
    _map_pins(doc,collect);table=tuple(sorted(pset));index={p:i for i,p in enumerate(table)}
    _map_pins(doc,lambda v:[index[p]for p in _pins(v)])
    manifest={d['context']:d for d in doc['declared_endpoints']}
    _require(len(manifest)==len(doc['declared_endpoints']),'distinct compact endpoint declarations')
    inventory=[]
    for i,e in enumerate(doc['endpoints']):
        ctx=e['context'];query=manifest[ctx]['query_sha'];frame=e.pop('captured_frame_wire')
        if frame is None:fs=None
        else:
            _require(type(frame)is str and len(frame)<=2<<20,'bounded compact captured Frame')
            w=bytes.fromhex(frame);_require(w.hex()==frame,'noncanonical compact captured Frame bytes');fs=_sha(w)
        receipt=e['receipt'];refusal=e['refused_frame'];source=receipt if receipt is not None else refusal
        _require((frame is None)==(source is None),'compact Frame/source inventory mismatch')
        if source is not None:_require(source['query_sha']==query and source['frame_sha']==fs,'compact Frame identity mismatch')
        inventory.append(dict(context=ctx,query_sha=query,frame_sha=fs,frame_wire=frame))
        e['captured_frame_ref']=i
    inventory_wire=encode(dict(version=INVENTORY_VERSION,namespace=doc['namespace'],frames=tuple(inventory)))
    _bounded(inventory_wire)
    wire=encode(dict(version=VERSION,namespace=doc['namespace'],conditional_replay_only=True,standalone_receipt=False,source_authenticated=False,
        execution_permitted=False,full_wire_sha=_sha(full_wire),full_wire_bytes=len(full_wire),inventory_sha=_sha(inventory_wire),inventory_bytes=len(inventory_wire),
        pin_table=table,payload=doc))
    _bounded(wire)
    return CompactCapturedTrajectoryTransport(wire,inventory_wire,_sha(full_wire),len(full_wire),_sha(inventory_wire))

def unpack_captured_trajectory_transport(wire,inventory_wire):
    """Pure exact reconstruction with explicit paid Frame inventory.

    Does not authenticate current source or permit execution.
    """
    header=_canonical(wire);inv=_canonical(inventory_wire)
    _require(set(header)=={'version','namespace','conditional_replay_only','standalone_receipt','source_authenticated','execution_permitted',
        'full_wire_sha','full_wire_bytes','inventory_sha','inventory_bytes','pin_table','payload'}and header['version']==VERSION and
        header['conditional_replay_only']is True and header['standalone_receipt']is False and header['source_authenticated']is False and
        header['execution_permitted']is False,'invalid compact conditional receipt')
    _require(type(header['full_wire_bytes'])is int and 1<=header['full_wire_bytes']<=MAX_WIRE and
        type(header['inventory_bytes'])is int and header['inventory_bytes']==len(inventory_wire)and header['inventory_sha']==_sha(inventory_wire),
        'compact shared Frame inventory mismatch')
    _require(set(inv)=={'version','namespace','frames'}and inv['version']==INVENTORY_VERSION and inv['namespace']==header['namespace'],
        'invalid compact inventory contract')
    table=_pins(header['pin_table']);_require(len(table)<=MAX_PINS and table==tuple(sorted(table)),'noncanonical compact pin table')
    used=set();expanded_bytes=0;sizes=tuple(len(encode(p))for p in table)
    def expand(v):
        nonlocal expanded_bytes
        _require(type(v)is list and all(type(i)is int and 0<=i<len(table)for i in v)and len(set(v))==len(v),'invalid compact pin reference')
        expanded_bytes+=sum(sizes[i]for i in v)
        _require(expanded_bytes<=header['full_wire_bytes'],'compact reference expansion exceeds claimed bounded receipt bytes')
        used.update(v);return [list(table[i])for i in v]
    doc=header['payload'];_require(type(doc)is dict and doc.get('version')==CAPTURED_VERSION and doc.get('namespace')==header['namespace'],'invalid compact captured payload')
    _map_pins(doc,expand)
    _require(used==set(range(len(table))),'unused compact pin reference')
    decl={d['context']:d for d in doc['declared_endpoints']}
    _require(type(inv['frames'])is list and len(inv['frames'])==len(doc['endpoints'])<=64 and len(decl)==len(doc['declared_endpoints']),'compact Frame inventory shape')
    for i,(r,f)in enumerate(zip(doc['endpoints'],inv['frames'],strict=True)):
        _require(type(r.get('captured_frame_ref'))is int and r.pop('captured_frame_ref')==i and 'captured_frame_wire'not in r,
            'noncanonical ordered compact Frame reference')
        _require(type(f)is dict and set(f)=={'context','query_sha','frame_sha','frame_wire'}and f['context']==r['context']and
            f['query_sha']==decl[r['context']]['query_sha'],'compact ordered Frame identity mismatch')
        frame=f['frame_wire'];source=r['receipt']if r['receipt']is not None else r['refused_frame']
        if frame is None:_require(f['frame_sha']is None and source is None,'unread compact endpoint claims Frame')
        else:
            _require(type(frame)is str and len(frame)<=2<<20 and source is not None,'bounded compact actual Frame')
            expanded_bytes+=len(frame)
            _require(expanded_bytes<=header['full_wire_bytes'],'compact Frame expansion exceeds claimed bounded receipt bytes')
            raw=bytes.fromhex(frame);_require(raw.hex()==frame and _sha(raw)==f['frame_sha']==source['frame_sha']and
                f['query_sha']==source['query_sha'],'compact actual Frame binding mismatch')
        r['captured_frame_wire']=frame
    full=encode(doc)
    _require(len(full)==header['full_wire_bytes']and _sha(full)==header['full_wire_sha'],'compact exact full advisory digest mismatch')
    # Enforce canonical first/only inventory and table representation;
    # deterministic packing of reconstructed bytes must equal both inputs.
    packed=pack_captured_trajectory_transport(full)
    _require(packed.wire==wire and packed.inventory_wire==inventory_wire,'noncanonical compact trajectory mapping')
    return full

@dataclass(frozen=True)
class CompactCapturedTrajectoryAdvisory:
    status:str
    transport:CompactCapturedTrajectoryTransport
    actual_source_calls:int
    actual_source_bytes:int
    conditional_replay_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def issue_compact_captured_trajectory_advisory(body,*,namespace,requests,paths,min_groups=2,mode='integer_cached',max_reads=64):
    _require(type(body)is KnowledgeBody,'explicit compact trajectory HKB owner')
    owner=body._owner;epoch=len(body._journal)
    current=issue_captured_reported_trajectory_advisory(body,namespace=namespace,requests=requests,paths=paths,min_groups=min_groups,mode=mode,max_reads=max_reads)
    packet=pack_captured_trajectory_transport(current.wire)
    _require(body._owner is owner and len(body._journal)==epoch,'external source changed during compact trajectory issue')
    return CompactCapturedTrajectoryAdvisory(current.status,packet,current.actual_source_calls,current.actual_source_bytes)

def verify_compact_captured_trajectory_advisory(body,*,wire,shared_inventory=None,replay_mode,**kwargs):
    """Explicit shared inventory or fresh local source replay; no source skip."""
    _bounded(wire)
    _require(type(replay_mode)is str and replay_mode in ('supplied_inventory','local_replay')and (shared_inventory is not None)==(replay_mode=='supplied_inventory'),
        'explicit compact trajectory replay mode')
    full=None if shared_inventory is None else unpack_captured_trajectory_transport(wire,shared_inventory)
    current=issue_compact_captured_trajectory_advisory(body,**kwargs)
    matched=current.transport.wire==wire and (shared_inventory is None or current.transport.inventory_wire==shared_inventory)
    if full is not None:matched=matched and _sha(full)==current.transport.full_wire_sha
    return current if matched else None
