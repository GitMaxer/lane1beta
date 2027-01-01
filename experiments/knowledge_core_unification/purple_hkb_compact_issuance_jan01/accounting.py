"""Reachable unique-object heap size and deterministic logical wire accounting.

Wire paths are explicit reconstructible payload components, not a checkpoint
restore feature, not a claim of process RSS or allocator savings.
"""
import gc,sys,types
import numpy as np
from ..hkb.contract import encode
from ..purple_hkb_complete_issuance_jan01.complete import _blocks
from ..purple_hkb_delta_issuance_jan01 import directory as old
from . import directory as new

SKIP=(type,types.ModuleType,types.FunctionType,types.BuiltinFunctionType,types.MethodType,types.CodeType)
def heap(obj,seen=None):
    seen=set() if seen is None else seen
    def visit(o):
        if id(o) in seen or isinstance(o,SKIP):return 0
        seen.add(id(o))
        if isinstance(o,np.ndarray):
            size=sys.getsizeof(o)
            return size+(visit(o.base) if o.base is not None else 0)
        size=sys.getsizeof(o)
        if isinstance(o,dict):return size+sum(visit(k)+visit(v) for k,v in o.items())
        if isinstance(o,types.MappingProxyType):return size+sum(visit(v) for v in gc.get_referents(o))
        if isinstance(o,(tuple,list,set,frozenset)):return size+sum(visit(v) for v in o)
        if isinstance(o,(str,bytes,bytearray,int,float,bool,complex,type(None))):return size
        if hasattr(o,"__dict__"):size+=visit(vars(o))
        for c in type(o).__mro__:
            slots=getattr(c,"__slots__",())
            if type(slots)is str:slots=(slots,)
            size+=sum(visit(getattr(o,k)) for k in slots if k not in ("__weakref__","__dict__") and hasattr(o,k))
        return size
    return visit(obj)

def tree_bytes(root,compact):
    if root is None:return 0
    return 1+(32 if compact else 64)+tree_bytes(root.left,compact)+tree_bytes(root.right,compact)

def wire(g,candidate=None):
    o=g.owner;m=g.issued.memory if candidate is None else candidate
    # Raw packets and exact revocation barriers form replayable source records;
    # all HKB and Atlas derived indices reconstructed, not counted as duplicate wire.
    schema=encode([o._owner.namespace,sorted(o._anchors),list(o.roles.items()),o._minimum,o._fast,o._deep,o._budget,
                   [(k,vars(v)) for k,v in o.parameters.items()],vars(o._atlas._limits)])
    journal=0
    for op,data in o._journal:
        payload=data if op=="write" else encode(data)
        journal+=5+len(payload)
    authority=4+len(schema)+journal
    geometry=sum(len(p.signal)+4+len(encode([getattr(p,"mode",None),[(s.key,hex(s.mask),s.proof) for s in p.slots]])) for p in _blocks(m))
    geometry+=len(encode([m.generation,m.predicates,m.seed,m.epoch,getattr(m,"width",None),getattr(m,"load_fraction",None)]))
    compact=type(g._source_root)is new.Node
    if compact:
        incidence=len(encode([(e,[(p.source_id,p.revision) for p in pins]) for e,pins in sorted(g.incidence.sources.items())]))
        rows=new.records(g._source_root)
        directory=sum(2+len(encode(k))+8+32 for k in rows)
    else:
        i=g.incidence
        incidence=len(encode([[(k,sorted(v.items())) for k,v in sorted(i.postings.items())],
                              [(k,sorted(v.items())) for k,v in sorted(i.events.items())],
                              [(k,sorted(v)) for k,v in sorted(i.sources.items())]]))
        rows=old.records(g._source_root);directory=len(encode(sorted(rows.items())))
    merkle=tree_bytes(g._source_root,compact)
    page_pins=len(encode([p[1] for p in g._page_pins.values()]))
    meta=incidence+directory+merkle+page_pins
    return dict(authority=authority,geometry=geometry,incidence=incidence,directory=directory,merkle=merkle,
                page_pins=page_pins,additional=meta,total=authority+geometry+meta)

def sizes(g,extra=()):
    seen=set();authority=heap(g.owner,seen);geometry=heap(g.issued.memory,seen)
    incremental=heap(g,seen)
    retained_extra=heap(extra,seen)
    return dict(authority=authority,geometry=geometry,additional=incremental,retained_extra=retained_extra,
                total=authority+geometry+incremental+retained_extra)

def pending_wire(g,candidate):
    """Logical payload while both immutable generations are simultaneously held."""
    assert g.pending is not None
    base=wire(g)
    d=g.pending;compact=type(g._source_root)is new.Node
    old_ids=set()
    def collect(n):
        if n is not None:
            old_ids.add(id(n));collect(n.left);collect(n.right)
    collect(g._source_root)
    def extra_nodes(n):
        if n is None or id(n) in old_ids:return 0
        return 1+(32 if compact else 64)+extra_nodes(n.left)+extra_nodes(n.right)
    read=new.lookup if compact else old.lookup
    rows=[(k,read(d.root,k)) for k in d.affected]
    if compact:
        changed_dir=sum(2+len(encode(k))+1+(40 if val is not None else 0) for k,val in rows)
    else:changed_dir=len(encode(rows))
    old_pages={id(p) for p in _blocks(g.issued.memory)}
    geometry=sum(len(p.signal)+4+len(encode([getattr(p,"mode",None),[(s.key,hex(s.mask),s.proof) for s in p.slots]])) for p in _blocks(candidate) if id(p) not in old_pages)
    geometry+=len(encode([candidate.generation,candidate.predicates,candidate.seed,candidate.epoch,getattr(candidate,"width",None),getattr(candidate,"load_fraction",None)]))
    delta_meta=changed_dir+extra_nodes(d.root)+len(encode([d.source_seal,d.count,d.epoch,d.serial]))
    return dict(base=base,changed_directory=changed_dir,new_path_nodes=extra_nodes(d.root),
                new_geometry=geometry,delta_metadata=delta_meta,total=base["total"]+geometry+delta_meta)
