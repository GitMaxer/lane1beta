"""Exact-spectrum prequalification before inverse solves. No source authority."""
from hashlib import sha256
from collections import defaultdict
import numpy as np
from ..hkb.contract import require
from ..hkb.superposition import values
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..hkb.compact_hybrid import _pack,_unpack,RAW,MODES
from ..purple_shared_basis_jan01.codec import (_assignment,pack_meta,shape,Page,page_wire,canonical,INTERNAL_TOL,LATTICE,lattice_pack,lattice_unpack,dictionary,Memory)
from ..purple_shared_basis_jan01.gate import source,prune
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..hkb.superposition import Slot
from .decoder import Q

def capture(slots,fields,policy,d,c):
    require(policy.carrier=='geo'and policy.lattice_bits==40,'integer capture policy')
    v=[_assignment(fields[s.key],d,policy)for s in slots];ids=b''.join(a[0]for a in v);levels=b''.join(a[1]for a in v);bits=tuple(b for a in v for b in a[2]);res=np.concatenate([a[3]for a in v],axis=0);n=sum(bits);meta=pack_meta(ids,levels,bits,policy)
    widths=(0,)if not n else tuple(w for w in (256,512)if 2*n<=w*.90);candidates=[]
    for w in widths:
        if n:
            try:a,_,cond=c.get(shape(slots,bits),w,policy.seed)
            except ValueError:continue
            sig=a@res.ravel();scale=np.sqrt(w);truth=np.rint(sig*scale*Q).astype(np.int64)
        else:sig=np.empty(0);scale=1.
        for mode in MODES+(LATTICE,)if n else(RAW,):
            payload=(lattice_pack(sig,scale,40)if mode==LATTICE else _pack(sig,mode,scale))if n else b''
            if payload is None:continue
            if n:
                raw=lattice_unpack(payload,w,scale,40)if mode==LATTICE else _unpack(payload,w,mode,scale)
                if raw is None or not np.isfinite(raw).all():
                    c.stats['precheck_refused']+=1;continue
                y=np.rint(raw*scale*Q)
                # Same exact integer spectrum is necessary for canonical
                # residual equality in a full-rank layout. Generic codec
                # payload must also be representable to floating roundoff.
                tolf=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(raw),initial=0)))
                if not np.array_equal(y,truth)or np.max(np.abs(raw-y/(scale*Q)),initial=0)>tolf:
                    c.stats['precheck_refused']+=1;continue
            p=Page(slots,w,mode,meta,payload,sha256(page_wire(slots,w,mode,meta,payload,policy)).hexdigest())
            cost=len(payload)+len(meta)+len(page_wire(slots,w,mode,meta,payload,policy));candidates.append(((cost,w,mode),p))
    # Decode/verify best candidate exactly once, fallback next candidate if
    # actual integer or canonical parity fails. All candidates remain
    # independent digital representations; no source value substitution.
    for _,p in sorted(candidates,key=lambda x:x[0]):
        c.stats['candidate_decodes']+=1;decoded=p.decode(policy,d,c)
        if decoded is not None and all(_same_field(decoded[s.key],fields[s.key])and np.max(np.abs(values(decoded[s.key])-values(fields[s.key])),initial=0.)<=INTERNAL_TOL and decoded[s.key].rows==tuple((i,l,canonical(q,policy))for i,l,q in fields[s.key].rows)for s in slots):return p
    return None

def pack(slots,fields,policy,d,c):
    if not slots:return ()
    p=capture(slots,fields,policy,d,c)
    if p is not None:return(p,)
    require(len(slots)>1,'unrecoverable exact residual slot')
    i=len(slots)//2;return pack(slots[:i],fields,policy,d,c)+pack(slots[i:],fields,policy,d,c)
def pages_for(slots,fields,policy,d,c):
    groups=defaultdict(list)
    for s in slots:groups[s.key[:5]+(s.key[6],)].append(s)
    pages=[]
    for _,ss in sorted(groups.items()):
        chunk=[];n=0
        for s in sorted(ss,key=lambda s:s.key):
            k=s.mask.bit_count()
            if chunk and (n+k>policy.max_facets or len(chunk)>=16):pages.extend(pack(tuple(chunk),fields,policy,d,c));chunk=[];n=0
            chunk.append(s);n+=k
        if chunk:pages.extend(pack(tuple(chunk),fields,policy,d,c))
    return tuple(pages)

def bootstrap(owner,policy,root,cache):
    slots=tuple(Slot(k,int(m,16),p)for k,(m,p)in sorted(records(root).items()));fields={s.key:source(owner,s.key,s)for s in slots}
    d=dictionary(fields,policy);pages=pages_for(slots,fields,policy,d,cache);pages,d,recode=prune(pages,d,policy,cache)
    return Memory.assemble(owner,policy,owner._atlas.epoch,d,pages),dict(source_fetch=len(fields),rebased=recode)
def revise(old,root,affected,cache):
    m=old.memory;expected=records(root);slots={k:Slot(k,int(v[0],16),v[1])for k,v in expected.items()};known=set();kept=[];build=[];fetch=0;decoded_fields={};changed=0
    for p in m.pages:
        survivors=tuple(slots[s.key]for s in p.slots if s.key in slots);known.update(s.key for s in survivors)
        if survivors==p.slots:kept.append(p);continue
        changed+=1
        if not survivors:continue
        oldf=p.decode(m.policy,m.templates,cache);require(oldf is not None,'unrecoverable prior page')
        for s in survivors:
            if s in p.slots:decoded_fields[s.key]=oldf[s.key]
            else:
                require(s.key in affected,'source declared delta mismatch');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
        build.extend(pack(survivors,decoded_fields,m.policy,m.templates,cache))
    new=tuple(s for k,s in sorted(slots.items())if k not in known)
    for s in new:
        require(s.key in affected,'new source omitted delta');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
    build.extend(pages_for(new,decoded_fields,m.policy,m.templates,cache))
    pages,d,rebase=prune(tuple(kept)+tuple(build),m.templates,m.policy,cache)
    return Memory.assemble(m.owner,m.policy,m.owner._atlas.epoch,d,pages),dict(source_fetch=fetch,changed_pages=changed,rebased=rebase,retired_templates=len(m.templates)-len(d),initial_reuse=len(kept))
