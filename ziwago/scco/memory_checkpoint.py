"""Versioned JSON long-term memory only. Explicit cold attach, no runtime resume.
No pickle, no host checkpoint mutation; verify configuration and slot dependencies.
The caller is responsible for matching host model/weights and stream semantics.
"""
from dataclasses import asdict
import hashlib,json,math,os,tempfile
from pathlib import Path
from .adaptive_runtime import AdaptiveMesh,Engram,adaptive_identity

MAX_BYTES=16*1024*1024

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def configuration(mesh):
    if not isinstance(mesh,AdaptiveMesh):raise TypeError('adaptive mesh required')
    c=mesh._streams[0]
    return dict(config=asdict(mesh.cfg),adaptive=adaptive_identity(mesh.adaptive),streams=list(mesh.stream_ids),edges=[asdict(e) for e in c.edges],pairs=[asdict(e) for e in c.pairs],recurrent=[asdict(e) for e in c.recurrent],zones=c.population_zones.tolist())

def fingerprint(mesh):return hashlib.sha256(canonical(configuration(mesh))).hexdigest()

def save_memory(mesh,path):
    if any(b['pending'] is not None for b in mesh.banks):raise ValueError('pending REC action; cannot save cold memory')
    payload=dict(schema=1,kind='scco-cold-memory',config_sha256=fingerprint(mesh),source_next_tick=mesh.next_tick,graph=mesh.graph())
    data=canonical(dict(payload=payload,sha256=hashlib.sha256(canonical(payload)).hexdigest()))
    if len(data)>MAX_BYTES:raise ValueError('memory file too large')
    path=Path(path);fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load_memory(mesh,path):
    if not isinstance(mesh,AdaptiveMesh) or mesh.next_tick!=mesh.start_tick or mesh.imported_memory or any(any(b['contacts']) for b in mesh.banks):raise ValueError('fresh empty adaptive mesh required')
    with open(path,'rb') as f:data=f.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES:raise ValueError('memory file too large')
    doc=json.loads(data);p=doc['payload']
    if doc['sha256']!=hashlib.sha256(canonical(p)).hexdigest():raise ValueError('memory checksum mismatch')
    if p['schema']!=1 or p['kind']!='scco-cold-memory' or p['config_sha256']!=fingerprint(mesh):raise ValueError('incompatible memory configuration')
    if type(p['source_next_tick']) is not int or p['source_next_tick']<0:raise ValueError('invalid source tick')
    if not isinstance(p['graph'],list) or len(p['graph'])!=len(mesh.banks):raise ValueError('stream count')
    prepared=[]
    for rows in p['graph']:
        limits=(mesh.adaptive.level1,mesh.adaptive.level2);starts=(mesh.base_width,mesh.base_width+limits[0]);contacts=[{},{}]
        if not isinstance(rows,list) or len(rows)>sum(limits):raise ValueError('invalid graph size')
        for row in rows:
            if set(row)!={'level','slot','pair','weight','stability','utility'}:raise ValueError('invalid graph fields')
            l,s,k=row['level'],row['slot'],row['pair']
            if type(l) is not int or l not in (0,1) or type(s) is not int or s!=starts[l]+len(contacts[l]) or len(contacts[l])>=limits[l]:raise ValueError('invalid slot')
            if not isinstance(k,list) or len(k)!=2 or any(type(x) is not int for x in k) or k[0]==k[1]:raise ValueError('invalid pair')
            domain=range(mesh.base_width) if l==0 else {c.slot for c in contacts[0].values()}
            if any(x not in domain for x in k) or tuple(k) in contacts[l] or (l==1 and not mesh.adaptive.hierarchy):raise ValueError('invalid dependency')
            for name,lo,hi in [('weight',1.5,2.5),('stability',0,1),('utility',-1,1)]:
                v=row[name]
                if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('invalid '+name)
            contacts[l][tuple(k)]=Engram(s,tuple(k),float(row['weight']),float(row['stability']),float(row['utility']))
        prepared.append(contacts)
    # Commit only after all streams pass validation.
    for b,c in zip(mesh.banks,prepared):b['contacts']=c
    mesh.imported_memory=True
    return dict(source_next_tick=p['source_next_tick'],destination_start_tick=mesh.start_tick,graph_digest=mesh.graph_digest())
