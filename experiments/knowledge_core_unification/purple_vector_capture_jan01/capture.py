"""Vectorized exact candidate writer. Existing source gate is sole authority.
Only canonical-grid rows skip original scalar canonicalization. Byte-identical
candidate choice (same policy, modes, width, precheck, cost and tie ordering).
"""
from collections import defaultdict
from hashlib import sha256
from time import perf_counter_ns
import numpy as np,zlib
from ..hkb.contract import require
from ..hkb.lattice import Field
from ..hkb.superposition import values,Slot
from ..hkb.compact_hybrid import _pack,_unpack,RAW,MODES
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_shared_basis_jan01.codec import (_assignment,pack_meta,shape,Page,page_wire,canonical,INTERNAL_TOL,LATTICE,lattice_pack,lattice_unpack,BASE,Memory,pack_slots)
from ..purple_shared_basis_jan01.gate import source,prune,revise as ordinary_flat
from ..purple_integer_residual_jan01.fast_capture import capture as ordinary_geo_capture,revise as ordinary_geo
from ..purple_integer_residual_jan01.decoder import Q
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_vector_lattice_jan01.decode import exact_grid,words,checked

def vector_pack(sig,scale,bits):
    # Same strict size threshold, LE bytes and zlib level/choice as original.
    require(bits==40,'exact vector lattice pack policy');x=np.rint(np.asarray(sig)*scale*Q)
    if not np.isfinite(x).all()or np.max(np.abs(x),initial=0.)>=2**62:return None
    x=x.astype(np.int64);size=next((k for k in range(1,9)if np.max(np.abs(x),initial=0)<2**(8*k-1)),8);lanes=np.asarray(x,dtype='<i8').reshape(-1).view(np.uint8).reshape(-1,8)[:,:size];raw=lanes.copy().tobytes();shuffle=lanes.T.copy().tobytes()if size>1 else raw;z=zlib.compress(shuffle,9);return bytes((size,int(len(z)<len(raw))))+(z if len(z)<len(raw)else raw)

def vector_assignment(slots,fields,policy,d,stats):
    require(policy.lattice_bits==40,'exact vector assignment policy');rows=[(s.key,i,l,p)for s in slots for i,l,p in fields[s.key].rows];require(0<len(rows)<=policy.max_facets and len(rows)==sum(s.mask.bit_count()for s in slots),'exact assignment row inventory');p=np.asarray([z[3]for z in rows],dtype=float);require(p.shape==(len(rows),3)and np.isfinite(p).all(),'actual source simplex rows');v=p*Q;r=np.rint(v);on=(v==r).all(axis=1)&(r>=0).all(axis=1)&(r<=Q).all(axis=1)&(r.sum(axis=1)==Q);grid=np.empty((len(rows),3),dtype=np.int64)
    grid[on]=r[on].astype(np.int64);stats['assignment_grid_rows']+=int(on.sum());stats['assignment_scalar_rows']+=int((~on).sum())
    # No vector approximation of arbitrary source values/ties: original
    # scalar canonical for any noncanonical-grid row, then exact grid check.
    for j in np.flatnonzero(~on):grid[j]=exact_grid(canonical(rows[int(j)][3],policy))
    labels=np.array([0,*[i for i,_ in d]],dtype=np.uint8);bases=np.stack([exact_grid(canonical(BASE,policy)),*[exact_grid(p)for _,p in d]]);dist=np.max(np.abs(grid[:,None,:]-bases[None,:,:]),axis=2);j=np.argmin(dist,axis=1);# first index tie exactly matches np.argmin original
    j[(j!=0)&(dist[np.arange(len(rows)),j].astype(float)/Q>.12)]=0
    delta=grid-bases[j];active=np.any(delta!=0,axis=1);ids=labels[j].tobytes();levels=bytes(z[2]for z in rows);bits=tuple(map(bool,active));res=delta[active,:2].astype(float)/Q
    expected={s.key:[]for s in slots}
    for (k,i,l,_),g in zip(rows,grid,strict=True):a,b,c=map(int,g);expected[k].append((i,l,(a/Q,b/Q,c/Q)))
    return ids,levels,bits,res,{k:tuple(v)for k,v in expected.items()}

def ordinary_assignment(slots,fields,policy,d):
    v=[_assignment(fields[s.key],d,policy)for s in slots];return b''.join(a[0]for a in v),b''.join(a[1]for a in v),tuple(b for a in v for b in a[2]),np.concatenate([a[3]for a in v],axis=0),{s.key:tuple((i,l,canonical(q,policy))for i,l,q in fields[s.key].rows)for s in slots}

def candidate_work(slots,policy,d):
    rows=sum(s.mask.bit_count()for s in slots);r=2*rows;w=512 if policy.carrier=='geo'else 0;q=3*rows
    geom=8*(5*q*q+8*r*r+12*len(slots)*w)+4096 if w else 0
    assignment=65536+rows*(len(d)+1)*3*8*3+rows*1024;payload=2*len(MODES+(LATTICE,))*(max(w,r)*16+8192)
    return geom+assignment+payload

def capture(slots,fields,policy,d,c,stats,mode='vector'):
    require(mode in('vector','sorted')and policy.lattice_bits==40 and policy.carrier in('geo','flat'),'explicit exact capture policy')
    t=perf_counter_ns();known=candidate_work(slots,policy,d);require(known<=c.work,'combined numeric capture workspace cap');stats['capture_work_peak']=max(stats['capture_work_peak'],known)
    try:
        if mode=='vector':
            t0=perf_counter_ns()
            try:ids,levels,bits,res,expected=vector_assignment(slots,fields,policy,d,stats)
            except (ValueError,TypeError,AttributeError,OverflowError,IndexError):stats['assignment_fallback']+=1;ids,levels,bits,res,expected=ordinary_assignment(slots,fields,policy,d)
            stats['assignment_ns']+=perf_counter_ns()-t0
        else:ids,levels,bits,res,expected=ordinary_assignment(slots,fields,policy,d)
        n=sum(bits);meta=pack_meta(ids,levels,bits,policy);geo=policy.carrier=='geo';widths=(0,)if not n or not geo else tuple(w for w in(256,512)if 2*n<=w*.90);candidates=[]
        for w in widths:
            if n and geo:
                try:a,_,cond=c.get(shape(slots,bits),w,policy.seed)
                except ValueError:continue
                sig=a@res.ravel();scale=np.sqrt(w);truth=np.rint(sig*scale*Q).astype(np.int64)
            else:sig=res.ravel();scale=1.
            for code in MODES+(LATTICE,)if n else(RAW,):
                t0=perf_counter_ns();payload=((vector_pack(sig,scale,40)if mode=='vector'else lattice_pack(sig,scale,40))if code==LATTICE else _pack(sig,code,scale))if n else b'';stats['pack_ns']+=perf_counter_ns()-t0
                if payload is None:continue
                if n and geo:
                    if code==LATTICE and mode=='vector':
                        try:raw=words(payload,w).astype(float)/(scale*Q)
                        except (ValueError,TypeError,zlib.error):raw=None
                    else:raw=lattice_unpack(payload,w,scale,40)if code==LATTICE else _unpack(payload,w,code,scale)
                    if raw is None or not np.isfinite(raw).all():c.stats['precheck_refused']+=1;continue
                    y=np.rint(raw*scale*Q);tolf=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(raw),initial=0)))
                    if not np.array_equal(y,truth)or np.max(np.abs(raw-y/(scale*Q)),initial=0)>tolf:c.stats['precheck_refused']+=1;continue
                p=Page(slots,w,code,meta,payload,sha256(page_wire(slots,w,code,meta,payload,policy)).hexdigest());cost=len(payload)+len(meta)+len(page_wire(slots,w,code,meta,payload,policy));candidates.append(((cost,w,code),p))
        stats['candidate_heap_peak']=max(stats['candidate_heap_peak'],heap(candidates))
        for _,p in sorted(candidates,key=lambda x:x[0]):
            c.stats['candidate_decodes']+=1;t0=perf_counter_ns();decoded=checked(p,policy,d,c,stats,'vector'if mode=='vector'else'ordinary');stats['candidate_decode_ns']+=perf_counter_ns()-t0
            if decoded is not None and all(_same_field(decoded[s.key],fields[s.key])and np.max(np.abs(values(decoded[s.key])-values(fields[s.key])),initial=0.)<=INTERNAL_TOL and decoded[s.key].rows==expected[s.key]for s in slots):stats['capture_pages']+=1;return p
        return None
    finally:stats['capture_ns']+=perf_counter_ns()-t

def pack(slots,fields,policy,d,c,stats,mode):
    if not slots:return()
    p=capture(slots,fields,policy,d,c,stats,mode)
    if p is not None:return(p,)
    require(len(slots)>1,'unrecoverable exact residual slot');i=len(slots)//2;return pack(slots[:i],fields,policy,d,c,stats,mode)+pack(slots[i:],fields,policy,d,c,stats,mode)
def pages_for(slots,fields,policy,d,c,stats,mode):
    groups=defaultdict(list)
    for s in slots:groups[s.key[:5]+(s.key[6],)].append(s)
    pages=[]
    for _,ss in sorted(groups.items()):
        chunk=[];n=0
        for s in sorted(ss,key=lambda s:s.key):
            k=s.mask.bit_count()
            if chunk and (n+k>policy.max_facets or len(chunk)>=16):pages.extend(pack(tuple(chunk),fields,policy,d,c,stats,mode));chunk=[];n=0
            if k>policy.max_facets:raise ValueError('slot exceeds exact page capacity')
            chunk.append(s);n+=k
        if chunk:pages.extend(pack(tuple(chunk),fields,policy,d,c,stats,mode))
    return tuple(pages)

def revise(old,root,affected,cache,stats,mode):
    m=old.memory;expected=records(root);slots={k:Slot(k,int(v[0],16),v[1])for k,v in expected.items()};known=set();kept=[];build=[];fetch=0;decoded_fields={};changed=0
    for p in m.pages:
        survivors=tuple(slots[s.key]for s in p.slots if s.key in slots);known.update(s.key for s in survivors)
        if survivors==p.slots:kept.append(p);continue
        changed+=1
        if not survivors:continue
        oldf=checked(p,m.policy,m.templates,cache,stats,'vector'if mode=='vector'else'ordinary');require(oldf is not None,'unrecoverable prior numeric page')
        for s in survivors:
            if s in p.slots:decoded_fields[s.key]=oldf[s.key]
            else:require(s.key in affected,'source declared delta mismatch');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
        build.extend(pack(survivors,decoded_fields,m.policy,m.templates,cache,stats,mode))
    new=tuple(s for k,s in sorted(slots.items())if k not in known)
    for s in new:require(s.key in affected,'new source omitted delta');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
    build.extend(pages_for(new,decoded_fields,m.policy,m.templates,cache,stats,mode))
    # Original template-anchor cascade/recode path unchanged.
    pages,d,rebase=prune(tuple(kept)+tuple(build),m.templates,m.policy,cache)
    return Memory.assemble(m.owner,m.policy,m.owner._atlas.epoch,d,pages),dict(source_fetch=fetch,changed_pages=changed,rebased=rebase,retired_templates=len(m.templates)-len(d),initial_reuse=len(kept))
