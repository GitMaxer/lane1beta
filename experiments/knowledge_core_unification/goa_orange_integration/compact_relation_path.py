"""G25 compact diagnostic same-owner relation path receipts.
No HKB authority recovered from wire; common lineage and repeated edges interned.
"""
from dataclasses import asdict
from hashlib import sha256
import json,math
from .compact_atlas import _encode,_table,_tuples,_keys,_count,MAX_BYTES
from .partial_relation_path import RelationBatch,OverlapPath,OverlapEdge

def _vec(v):
    if type(v)is not tuple or not v or not all(type(x)in(float,int)and math.isfinite(x)for x in v):raise ValueError('finite overlap vector')
    return tuple(map(float,v))

def _canonical_lineage(v,width):
    if type(v)is not tuple or any(type(x)is not tuple or len(x)!=width for x in v)or v!=tuple(sorted(set(v))):raise ValueError('canonical source lineage')
    return v

def compact_paths(batch):
    if type(batch)is not RelationBatch or batch.execution_permitted or len(batch.paths)>64:raise ValueError('bounded diagnostic batch required')
    rows=[];edges,ei=_table();pins,pi=_table();roles,ri=_table();patoms,pai=_table();ratoms,rai=_table()
    all_edges=[e for p in batch.paths for e in p.edges]
    common_p=set.intersection(*(set(e.pins)for e in all_edges))if all_edges else set()
    common_r=set.intersection(*(set(e.roles)for e in all_edges))if all_edges else set()
    cp=tuple(pai(x)for x in sorted(common_p));cr=tuple(rai(x)for x in sorted(common_r))
    for p in batch.paths:
        if type(p)is not OverlapPath or p.execution_permitted or not 2<=len(p.anchors)<=64 or any(type(x)is not str or not x for x in p.anchors):raise ValueError('diagnostic path')
        if p.status=='candidate_only':
            _vec(p.displacement)
            if len(p.edges)!=len(p.anchors)-1 or type(p.unknown_target_rank)is not int or p.unknown_target_rank<0 or type(p.map_digest)is not str or len(p.map_digest)!=64 or any(c not in '0123456789abcdef'for c in p.map_digest) or type(p.overlap_length)not in (int,float)or not math.isfinite(p.overlap_length)or p.overlap_length<0:raise ValueError('complete partial path required')
        elif p.edges or p.displacement or p.overlap_length is not None or p.unknown_target_rank is not None or p.map_digest is not None:raise ValueError('refused path cannot contain coordinates')
        ids=[]
        for e,a,b in zip(p.edges,p.anchors,p.anchors[1:]):
            if type(e)is not OverlapEdge or (e.left,e.right)!=(a,b)or len(e.delta)!=len(p.displacement):raise ValueError('ordered edge mismatch')
            _vec(e.delta);_canonical_lineage(e.pins,5);_canonical_lineage(e.roles,7)
            ids.append(ei((a,b,e.delta,pi(tuple(pai(x)for x in e.pins if x not in common_p)),ri(tuple(rai(x)for x in e.roles if x not in common_r)))))
        rows.append((p.status,p.anchors,tuple(ids),p.displacement,p.overlap_length,p.unknown_target_rank,p.map_digest))
    payload=dict(version='goa.relation-path.compact.v1',status=batch.status,paths=rows,edges=edges,pin_atoms=patoms,role_atoms=ratoms,pins=pins,roles=roles,common_pins=cp,common_roles=cr,calls=_count(batch.hkb_calls),inspected=_count(batch.hkb_inspected),execution_permitted=False)
    raw=_encode(payload);wire=_encode(dict(payload=payload,sha256=sha256(raw).hexdigest()))
    if len(wire)>MAX_BYTES:raise ValueError('bounded path receipt')
    return wire

def restore_paths(raw):
    if type(raw)is not bytes or not 0<len(raw)<=MAX_BYTES:raise ValueError('bounded path bytes')
    def unique(items):
        d=dict(items)
        if len(d)!=len(items):raise ValueError('duplicate JSON key')
        return d
    env=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
    _keys(env,('payload','sha256'));p=env['payload']
    if sha256(_encode(p)).hexdigest()!=env['sha256']:raise ValueError('receipt damage')
    _keys(p,('version','status','paths','edges','pin_atoms','role_atoms','pins','roles','common_pins','common_roles','calls','inspected','execution_permitted'))
    if p['version']!='goa.relation-path.compact.v1'or p['execution_permitted']is not False:raise ValueError('diagnostic receipt only')
    rows,edges,pa,ra,pins,roles,cp,cr=(_tuples(p[k])for k in ('paths','edges','pin_atoms','role_atoms','pins','roles','common_pins','common_roles'))
    if not all(type(t)is tuple for t in (rows,edges,pa,ra,pins,roles,cp,cr))or len(rows)>64:raise ValueError('receipt table')
    def get(tab,i):
        if type(i)is not int or not 0<=i<len(tab):raise ValueError('invalid table reference')
        return tab[i]
    common_p=tuple(get(pa,i)for i in cp);common_r=tuple(get(ra,i)for i in cr)
    def edge(i):
        e=get(edges,i)
        if type(e)is not tuple or len(e)!=5:raise ValueError('edge record')
        a,b,d,pi,ri=e
        pp=tuple(sorted(common_p+tuple(get(pa,j)for j in get(pins,pi))));rr=tuple(sorted(common_r+tuple(get(ra,j)for j in get(roles,ri))))
        return OverlapEdge(a,b,d,pp,rr)
    out=[]
    for r in rows:
        if type(r)is not tuple or len(r)!=7:raise ValueError('path record')
        status,anchors,indices,delta,length,unknown,digest=r
        out.append(OverlapPath(status,anchors,tuple(edge(i)for i in indices),delta,length,unknown,digest))
    result=RelationBatch(p['status'],tuple(out),_count(p['calls']),_count(p['inspected']))
    if compact_paths(result)!=raw:raise ValueError('noncanonical receipt')
    return result

def naive_paths(batch):return _encode(asdict(batch))
