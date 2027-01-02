"""G38 compact diagnostic product result, preserving separate factors.

Canonical table interning, per-factor common source/role lineage, exact
coordinates and context shares. Decoding cannot recover live HKB authority.
"""
from dataclasses import asdict
from hashlib import sha256
import json,math
from .compact_atlas import _encode,_table,_tuples,_keys,_count,MAX_BYTES
from .compact_relation_path import _vec,_canonical_lineage
from .context_product_atlas import ProductBatch,ProductResult,ProductCandidate,FactorContribution
from .overlap_product_atlas import OverlapProductBatch,OverlapProductResult,OverlapProductCandidate,OverlapContribution

def _num(v,positive=False):
    if type(v)not in (int,float)or not math.isfinite(v)or v<0 or positive and v<=0:raise ValueError('finite nonnegative product scalar')
    return v

def _name(v):
    if type(v)is not str or not v:raise ValueError('explicit identity')
    return v

def _digest(v):
    if type(v)is not str or len(v)!=64 or any(c not in '0123456789abcdef'for c in v):raise ValueError('exact map identity')
    return v

def _counter_check(batch,partial):
    if type(batch.factor_calls)is not tuple or len(batch.factor_calls)>16 or len({v[0]for v in batch.factor_calls})!=len(batch.factor_calls):raise ValueError('factor counters')
    for v in batch.factor_calls:
        if type(v)is not tuple or len(v)!=3:raise ValueError('factor counter row')
        _name(v[0]);_count(v[1]);_count(v[2])
    shared=batch.shared_calls if partial else ()
    if type(shared)is not tuple or len(shared)>32:raise ValueError('shared counters')
    names={v[0]for v in batch.factor_calls}
    for v in shared:
        if type(v)is not tuple or len(v)!=4 or type(v[1])is not tuple or len(v[1])<2 or len(set(v[1]))!=len(v[1])or not set(v[1])<=names:raise ValueError('shared counter row')
        _name(v[0]);_count(v[2]);_count(v[3])
    if sum(v[1]for v in batch.factor_calls)+sum(v[2]for v in shared)!=batch.hkb_calls or sum(v[2]for v in batch.factor_calls)+sum(v[3]for v in shared)!=batch.hkb_inspected:raise ValueError('unaccounted product source reads')

def compact_product(batch):
    partial=type(batch)is OverlapProductBatch
    if not partial and type(batch)is not ProductBatch or batch.execution_permitted or len(batch.results)>64:raise ValueError('typed diagnostic product')
    _counter_check(batch,partial)
    result_type=OverlapProductResult if partial else ProductResult;candidate_type=OverlapProductCandidate if partial else ProductCandidate;factor_type=OverlapContribution if partial else FactorContribution
    common={};count=0
    for result in batch.results:
        if type(result)is not result_type or result.execution_permitted or type(result.candidates)is not tuple or len(result.candidates)>(128 if partial else 4096):raise ValueError('bounded product result')
        for c in result.candidates:
            if type(c)is not candidate_type or c.execution_permitted or type(c.factors)is not tuple or not 1<=len(c.factors)<=(8 if partial else 16):raise ValueError('bounded product candidate')
            count+=len(c.factors)
            if count>32768:raise ValueError('bounded contribution inventory')
            if len({v.name for v in c.factors})!=len(c.factors):raise ValueError('distinct product factors')
            for v in c.factors:
                if type(v)is not factor_type:raise ValueError('typed contribution')
                k=(_name(v.name),_digest(v.map_digest),_num(v.scale,True))
                pp=set(_canonical_lineage(v.pins,5));rr=set(_canonical_lineage(v.roles,7))
                if not pp or not rr:raise ValueError('explicit source lineage')
                if k not in common:common[k]=(pp,rr)
                else:common[k][0].intersection_update(pp);common[k][1].intersection_update(rr)
    desc,di=_table();pa,pai=_table();ra,rai=_table();pin,pi=_table();role,ri=_table();vectors,vi=_table();factor,fi=_table()
    commons=[]
    for k,(pp,rr)in common.items():
        di(k);commons.append((tuple(pai(x)for x in sorted(pp)),tuple(rai(x)for x in sorted(rr))))
    rows=[]
    for result in batch.results:
        rs=[]
        for c in result.candidates:
            fs=[]
            for v in c.factors:
                k=(v.name,v.map_digest,v.scale);pp,rr=common[k]
                lineage=(pi(tuple(pai(x)for x in v.pins if x not in pp)),ri(tuple(rai(x)for x in v.roles if x not in rr)))
                if partial:
                    if type(v.unknown_rank)is not int or v.unknown_rank<0 or len(v.projected_overlap)!=len(v.observed_query_overlap):raise ValueError('explicit unknown rank')
                    a,b=vi(_vec(v.projected_overlap)),vi(_vec(v.observed_query_overlap))
                    row=(di(k),_num(v.share,True),_num(v.overlap_distance),a,*lineage,b,v.unknown_rank)
                else:row=(di(k),_num(v.share,True),_num(v.raw_squared_distance),vi(_vec(v.coordinate)),*lineage)
                fs.append(fi(row))
            if not math.isclose(sum(v.share for v in c.factors),1.,rel_tol=0,abs_tol=2e-12):raise ValueError('context shares')
            distance=_num(c.overlap_score if partial else c.squared_distance)
            expected=float(sum(v.share*(v.overlap_distance if partial else v.raw_squared_distance)/(v.scale*v.scale)for v in c.factors))
            if distance!=expected:raise ValueError('product score inconsistent with factors')
            rs.append((_name(c.identity),_name(c.anchor),distance,tuple(fs)))
        rows.append((_name(result.status),tuple(rs),result.refusals))
    payload=dict(version='goa.product.compact.v1',partial=partial,rows=rows,descriptors=desc,common=commons,pin_atoms=pa,role_atoms=ra,pins=pin,roles=role,vectors=vectors,factors=factor,factor_calls=batch.factor_calls,shared_calls=batch.shared_calls if partial else (),calls=_count(batch.hkb_calls),inspected=_count(batch.hkb_inspected),execution_permitted=False)
    raw=_encode(payload);wire=_encode(dict(payload=payload,sha256=sha256(raw).hexdigest()))
    if len(wire)>MAX_BYTES:raise ValueError('bounded compact product receipt')
    return wire

def restore_product(raw):
    if type(raw)is not bytes or not 0<len(raw)<=MAX_BYTES:raise ValueError('bounded product bytes')
    def unique(items):
        d=dict(items)
        if len(d)!=len(items):raise ValueError('duplicate JSON key')
        return d
    env=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
    _keys(env,('payload','sha256'));p=env['payload']
    if sha256(_encode(p)).hexdigest()!=env['sha256']:raise ValueError('receipt damage')
    _keys(p,('version','partial','rows','descriptors','common','pin_atoms','role_atoms','pins','roles','vectors','factors','factor_calls','shared_calls','calls','inspected','execution_permitted'))
    if p['version']!='goa.product.compact.v1'or p['execution_permitted']is not False or type(p['partial'])is not bool:raise ValueError('diagnostic product')
    partial=p['partial'];rows,desc,common,pa,ra,pins,roles,vectors,fs=(_tuples(p[k])for k in ('rows','descriptors','common','pin_atoms','role_atoms','pins','roles','vectors','factors'))
    if not all(type(v)is tuple for v in (rows,desc,common,pa,ra,pins,roles,vectors,fs))or len(rows)>64 or len(desc)!=len(common):raise ValueError('bounded tables')
    def get(tab,i):
        if type(i)is not int or not 0<=i<len(tab):raise ValueError('invalid table reference')
        return tab[i]
    def contrib(i):
        row=get(fs,i)
        if type(row)is not tuple or len(row)!=(8 if partial else 6):raise ValueError('factor row')
        d,share,distance,x,pp,rr=row[:6];name,digest,scale=get(desc,d);cp,cr=get(common,d)
        p0=tuple(sorted(tuple(get(pa,j)for j in cp)+tuple(get(pa,j)for j in get(pins,pp))))
        r0=tuple(sorted(tuple(get(ra,j)for j in cr)+tuple(get(ra,j)for j in get(roles,rr))))
        if partial:
            y,unknown=row[6:];return OverlapContribution(name,digest,share,scale,get(vectors,x),get(vectors,y),unknown,distance,p0,r0)
        return FactorContribution(name,digest,share,scale,distance,get(vectors,x),p0,r0)
    out=[]
    for row in rows:
        if type(row)is not tuple or len(row)!=3:raise ValueError('result row')
        status,cs,ref=row;items=[]
        for x in cs:
            if type(x)is not tuple or len(x)!=4:raise ValueError('candidate row')
            identity,anchor,distance,idx=x;values=tuple(contrib(i)for i in idx)
            items.append((OverlapProductCandidate if partial else ProductCandidate)(identity,anchor,distance,values))
        out.append((OverlapProductResult if partial else ProductResult)(status,tuple(items),ref))
    args=(tuple(out),_tuples(p['factor_calls']),_count(p['calls']),_count(p['inspected']))
    result=OverlapProductBatch(*args,_tuples(p['shared_calls']))if partial else ProductBatch(*args)
    if compact_product(result)!=raw:raise ValueError('noncanonical receipt')
    return result

def naive_product(batch):return _encode(asdict(batch))
