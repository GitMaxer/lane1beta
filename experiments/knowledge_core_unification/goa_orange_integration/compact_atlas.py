"""Compact read-only AtlasQueryBatch receipts; no live authority on decode.

Deduplicate geometry, individual sources/roles and their index sets, plus
effect-ID sets across a bounded query batch. SHA256 detects accidental damage, not
malicious content authentication. Deserialized results remain diagnostics;
any future execution must independently qualify the live HKB owner.
"""
from dataclasses import asdict
from hashlib import sha256
import json,math
from .atlas_query import AtlasQueryBatch,AtlasQueryResult,RankedCandidate

MAX_BYTES=16<<20


def _encode(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _table():
    arr=[];memo={}
    def intern(x):
        if x not in memo:memo[x]=len(arr);arr.append(x)
        return memo[x]
    return arr,intern


def compact(batch):
    if type(batch) is not AtlasQueryBatch or batch.execution_permitted:raise ValueError('diagnostic atlas batch required')
    geo,gi=_table();pin_atoms,pai=_table();pins,pi=_table();role_atoms,rai=_table();roles,ri=_table();effects,ei=_table();queries=[]
    candidates=[c for r in batch.results for c in r.candidates]
    common_p=set.intersection(*(set(c.pins)for c in candidates)) if candidates else set()
    common_r=set.intersection(*(set(c.roles)for c in candidates)) if candidates else set()
    common_pin_ids=tuple(pai(p)for p in sorted(common_p));common_role_ids=tuple(rai(r)for r in sorted(common_r))
    for r in batch.results:
        if type(r) is not AtlasQueryResult or r.execution_permitted:raise ValueError('diagnostic query required')
        cs=[]
        for c in r.candidates:
            if type(c)is not RankedCandidate or c.execution_permitted or not math.isfinite(c.squared_distance):raise ValueError('diagnostic candidate required')
            if c.pins!=tuple(sorted(set(c.pins))) or c.roles!=tuple(sorted(set(c.roles))):raise ValueError('canonical unique source lineage required')
            cs.append((gi((c.identity,c.anchor,c.coordinate)),c.squared_distance,pi(tuple(pai(p)for p in c.pins if p not in common_p)),ri(tuple(rai(r)for r in c.roles if r not in common_r)),ei(c.metric_evidence)))
        queries.append((r.status,cs,r.refusals,r.hkb_calls,r.hkb_inspected,r.map_digest))
    payload=dict(version='goa.atlas-batch.compact.v3',geometry=geo,pin_atoms=pin_atoms,pins=pins,common_pins=common_pin_ids,role_atoms=role_atoms,roles=roles,common_roles=common_role_ids,effects=effects,queries=queries,calls=batch.hkb_calls,inspected=batch.hkb_inspected,execution_permitted=False)
    raw=_encode(payload);wire=_encode(dict(payload=payload,sha256=sha256(raw).hexdigest()))
    if len(wire)>MAX_BYTES:raise ValueError('compact receipt exceeds budget')
    return wire


def _tuples(value):
    if isinstance(value,list):return tuple(_tuples(v)for v in value)
    return value


def _keys(x,keys):
    if type(x)is not dict or set(x)!=set(keys):raise ValueError('invalid receipt fields')


def _count(v):
    if type(v)is not int or v<0:raise ValueError('invalid count')
    return v


def restore(raw):
    """Restore diagnostic values only; intentionally no HKB authority object."""
    if type(raw)is not bytes or not 0<len(raw)<=MAX_BYTES:raise ValueError('invalid receipt bytes')
    def unique(items):
        d=dict(items)
        if len(d)!=len(items):raise ValueError('duplicate JSON key')
        return d
    try:env=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
    except (UnicodeDecodeError,json.JSONDecodeError) as e:raise ValueError('invalid receipt syntax')from e
    _keys(env,('payload','sha256'));p=env['payload'];
    if sha256(_encode(p)).hexdigest()!=env['sha256']:raise ValueError('receipt damage')
    _keys(p,('version','geometry','pin_atoms','pins','common_pins','role_atoms','roles','common_roles','effects','queries','calls','inspected','execution_permitted'))
    if p['version']!='goa.atlas-batch.compact.v3' or p['execution_permitted'] is not False:raise ValueError('not a diagnostic receipt')
    geo,pin_atoms,pins,role_atoms,roles,effects,queries=(_tuples(p[k])for k in ('geometry','pin_atoms','pins','role_atoms','roles','effects','queries'))
    if not all(type(v)is tuple for v in (geo,pin_atoms,pins,role_atoms,roles,effects,queries)) or len(queries)>64:raise ValueError('invalid receipt tables')
    def get(tab,idx):
        if type(idx)is not int or not 0<=idx<len(tab):raise ValueError('invalid table reference')
        return tab[idx]
    if type(p['common_pins'])is not list or type(p['common_roles'])is not list:raise ValueError('invalid common lineage table')
    common_p=tuple(get(pin_atoms,i)for i in p['common_pins']);common_r=tuple(get(role_atoms,i)for i in p['common_roles'])
    out=[]
    for q in queries:
        if type(q)is not tuple or len(q)!=6:raise ValueError('invalid query')
        status,cs,refusals,calls,inspected,digest=q
        if type(status)is not str or type(cs)is not tuple or type(refusals)is not tuple:raise ValueError('invalid query data')
        if digest is not None and (type(digest)is not str or len(digest)!=64 or any(k not in '0123456789abcdef'for k in digest)):raise ValueError('invalid map digest')
        candidates=[]
        for v in cs:
            if type(v)is not tuple or len(v)!=5:raise ValueError('invalid candidate record')
            g,d,pi,ri,ei=v;g=get(geo,g)
            if type(g)is not tuple or len(g)!=3 or not all(type(x)is str for x in g[:2]) or type(g[2])is not tuple or not g[2] or not all(type(x)in (float,int)and math.isfinite(x)for x in g[2]):raise ValueError('invalid geometry')
            if type(d)not in (float,int)or not math.isfinite(d)or d<0:raise ValueError('invalid distance')
            ps,rs=get(pins,pi),get(roles,ri)
            if type(ps)is not tuple or type(rs)is not tuple:raise ValueError('invalid lineage set reference')
            mappings=(tuple(sorted(common_p+tuple(get(pin_atoms,i)for i in ps))),tuple(sorted(common_r+tuple(get(role_atoms,i)for i in rs))),get(effects,ei))
            if not all(type(x)is tuple for x in mappings) or not all(type(x)is tuple and len(x)==5 for x in mappings[0]) or not all(type(x)is tuple and len(x)==7 for x in mappings[1]) or not all(type(x)is str for x in mappings[2]):raise ValueError('invalid source lineage')
            candidates.append(RankedCandidate(*g,float(d),*mappings))
        out.append(AtlasQueryResult(status,tuple(candidates),refusals,_count(calls),_count(inspected),digest))
    result=AtlasQueryBatch(tuple(out),_count(p['calls']),_count(p['inspected']))
    if compact(result)!=raw:raise ValueError('noncanonical or unused receipt entries')
    return result


def naive_bytes(batch):return len(_encode(asdict(batch)))
