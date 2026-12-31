"""Bounded canonical durable snapshot; externally pinned, independently fitted grammar."""
from hashlib import sha256
import json
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_batched_source_p148.batch import Batch
from ..purple_vsa2_incremental_codebook_p151.reuse import Reuse
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,Grammar
from ..purple_vsa2_context_sense_p124.sense import Evidence,SenseMemory,_pin,_sha,_name
from ..purple_vsa2_domain_alias_p139.alias import Evidence as AliasEvidence,AliasMemory,Aware
MAX=16<<20

def canon(o):return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def memory_wire(m):return {'rows':[(r.source,r.group,r.kind,r.view,r.label,r.revision) for r in m.rows],'retired':m.retired}
def stable_wire(X):
    p=X.plan;A=p.aware;B=A.base
    return {'version':1,'revision':X.revision,'parent':X.parent,'grammar':p.grammar.digest,'width':B.width,'seed':B.seed,'layout':B.layout,'lanes':[memory_wire(m) for m in (p.lexical,p.domain,p.scope,p.connector)],'sense':{'rows':[r.wire() for r in A.memory.rows],'retired':A.memory.retired},'alias':{'rows':[(r.source_a,r.source_b,r.group,r.surface,r.domain,r.canonical,r.revision) for r in A.aliases.rows],'retired':A.aliases.retired}}
def dump(X):
    if type(X) is not Snapshot:raise ValueError('typed snapshot')
    blob=canon(stable_wire(X))
    if len(blob)>MAX:raise ValueError('bounded snapshot')
    return blob

def pairs(xs):
    out={}
    for k,v in xs:
        if k in out:raise ValueError('duplicate JSON key')
        out[k]=v
    return out

def bad_constant(v):raise ValueError('nonfinite JSON')
def typed(x,keys):
    if type(x) is not dict or set(x)!=set(keys):raise ValueError('wire fields')
def bounded(x):
    typed(x,('rows','retired'))
    if type(x['rows']) is not list or type(x['retired']) is not list or len(x['rows'])+len(x['retired'])>8192:raise ValueError('wire row count')
def obs_memory(x):
    bounded(x);rows=[];ret=[];used_s=set();used_g=set()
    for r in x['rows']:
        if type(r) is not list or len(r)!=6:raise ValueError('observation row')
        a,b,k,v,l,rev=r;_name(b);_name(l);rows.append(Observation(a,b,k,tuple(tuple(p) for p in v),l,rev))
    for r in x['retired']:
        if type(r) is not list or len(r)!=2:raise ValueError('retirement row')
        a,b=r;_sha(a);_name(b);ret.append((a,b))
    for a,b in [(r.source,r.group) for r in rows]+ret:
        if a in used_s or b in used_g:raise ValueError('duplicate observation source or group')
        used_s.add(a);used_g.add(b)
    return Memory(tuple(rows),tuple(ret))

def restore(blob,grammar,*,expected_blob,expected_snapshot):
    if type(blob) is not bytes or len(blob)>MAX or sha256(blob).hexdigest()!=expected_blob:raise ValueError('external blob pin')
    _sha(expected_snapshot)
    if type(grammar) is not Grammar or not grammar.current:raise ValueError('independently fitted grammar')
    o=json.loads(blob,object_pairs_hook=pairs,parse_constant=bad_constant)
    typed(o,('version','revision','parent','grammar','width','seed','layout','lanes','sense','alias'))
    if canon(o)!=blob or type(o['version']) is not int or o['version']!=1 or type(o['revision']) is not int or o['revision']<0 or type(o['seed']) is not int or type(o['width']) is not int or o['width'] not in (256,512) or o['grammar']!=grammar.digest:raise ValueError('wire namespace/version')
    rev,parent=o['revision'],o['parent']
    if rev==0:
        if parent is not None:raise ValueError('unexpected parent')
    else:_sha(parent)
    if type(o['lanes']) is not list or len(o['lanes'])!=4:raise ValueError('lane count')
    l,d,s,j=map(obs_memory,o['lanes']);m=o['sense'];a=o['alias'];bounded(m);bounded(a)
    M=SenseMemory(tuple(Evidence(*r) for r in m['rows']),tuple(tuple(r) for r in m['retired']));A=AliasMemory(tuple(AliasEvidence(*r) for r in a['rows']),tuple(tuple(r) for r in a['retired']))
    if type(o['layout']) is not list or len(o['layout'])>8192:raise ValueError('page count')
    layout=tuple((d,tuple(tuple(k) for k in cells)) for d,cells in o['layout'])
    numeric=Stable(M,o['width'],o['seed'],False,layout);aware=Aware(numeric,A)
    pins=(grammar.digest,l.digest,d.digest,s.digest,j.digest,aware.pin);p=Plan(grammar,l,d,s,j,aware,pins);c=Reuse.compile(numeric);b=Batch(p,c)
    pin=_pin(('P152',rev,parent,p.digest,c.pin))
    if pin!=expected_snapshot:raise ValueError('external snapshot pin')
    X=object.__new__(Snapshot)
    for k,v in dict(plan=p,batch=b,revision=rev,parent=parent,pin=pin).items():object.__setattr__(X,k,v)
    if dump(X)!=blob:raise ValueError('wire roundtrip')
    return X
