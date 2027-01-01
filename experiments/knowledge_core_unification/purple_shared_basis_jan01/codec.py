"""One exact M carrier: shared anchored triangle templates + local residuals.
Ordinal levels are always exact. Dictionary values alone are never facts.
Geometry binds only nonzero residuals; all-shared pages are explicitly width0.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from collections import Counter,defaultdict,OrderedDict
from types import MappingProxyType
from time import perf_counter
import zlib,struct
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.lattice import Field
from ..hkb.superposition import Slot,TOL,LIMIT,_probe,values
from ..hkb.compact_hybrid import _pack,_unpack,MODES,RAW,GCD,RATIONAL
from ..hkb.affine_capacity import _valid_key
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor
from ..purple_compact_sole_jan01.carrier import valid_slot
INTERNAL_TOL=1e-12
LATTICE=7
Q=1<<31;BASE=np.array((1/3,1/3,1/3))
@dataclass(frozen=True)
class Policy:
    predicates:tuple
    seed:int
    carrier:str
    shared:bool
    max_entries:int=64
    min_anchors:int=3
    max_facets:int=128
    lattice_bits:int=0
    def __post_init__(self):
        require(type(self.predicates)is tuple and 0<len(self.predicates)<=32 and tuple(sorted(set(self.predicates)))==self.predicates and type(self.seed)is int and 0<=self.seed<2**32 and self.carrier in ('geo','flat')and type(self.shared)is bool and type(self.max_entries)is int and 0<=self.max_entries<=127 and type(self.min_anchors)is int and 2<=self.min_anchors<=16 and type(self.max_facets)is int and 1<=self.max_facets<=128 and type(self.lattice_bits)is int and self.lattice_bits in (0,40),'fixed shared codec policy')
    def wire(self):return (self.predicates,self.seed,self.carrier,self.shared,self.max_entries,self.min_anchors,self.max_facets,self.lattice_bits)
def digest(x):return sha256(encode(x)).hexdigest()
def triangle(p):
    p=np.asarray(p,dtype=float);require(p.shape==(3,)and np.isfinite(p).all()and min(p)>=-TOL and max(p)<=1+TOL and abs(p.sum()-1)<=TOL,'triangle')
    p=np.clip(p,0.,1.);p/=p.sum();return tuple(map(float,p))
def canonical(p,policy):
    p=triangle(p)
    if not policy.lattice_bits:return p
    q=1<<policy.lattice_bits;a=int(round(p[0]*q));b=int(round(p[1]*q))
    if a+b>q:b=q-a
    return (a/q,b/q,(q-a-b)/q)
def key(p):return tuple(int(round(x*1e12))for x in p[:2])
def dictionary(fields,policy):
    if not policy.shared:return ()
    counts=defaultdict(set);values={}
    for k,f in fields.items():
        for _,_,p in f.rows:
            p=canonical(p,policy);t=key(p);counts[t].add(k);values[t]=p
    ordered=sorted(((-len(ks),t)for t,ks in counts.items()if len(ks)>=policy.min_anchors))
    return tuple((i+1,values[t])for i,(_,t)in enumerate(ordered[:policy.max_entries]))
def valid_dictionary(d,policy):
    try:
        require(type(d)is tuple and len(d)<=policy.max_entries and (policy.shared or not d),'dictionary envelope')
        require(all(type(i)is int and 1<=i<=127 and type(p)is tuple and len(p)==3 and np.max(np.abs(np.asarray(p)-triangle(p)))<=1e-14 for i,p in d),'template')
        return tuple(i for i,_ in d)==tuple(sorted(set(i for i,_ in d))) and len({key(p)for _,p in d})==len(d)
    except (ValueError,TypeError,AttributeError):return False
def _assignment(f,d,policy):
    ids=[];levels=[];res=[];bits=[]
    bases=np.array([canonical(BASE,policy),*[p for _,p in d]],dtype=float);labels=[0,*[i for i,_ in d]]
    for _,lev,p in f.rows:
        p=np.asarray(canonical(p,policy));dist=np.max(np.abs(bases-p),axis=1);j=int(np.argmin(dist))
        # Prefer exact/near shared motif; arbitrary unstructured triangle
        # uses neutral baseline, not a gratuitous dependency.
        if j and dist[j]>.12:j=0
        delta=p-bases[j];active=bool(np.any(delta!=0))if policy.lattice_bits else bool(np.max(np.abs(delta))>1e-12)
        ids.append(labels[j]);levels.append(lev);bits.append(active)
        if active:res.append(delta[:2])
    return bytes(ids),bytes(levels),tuple(bits),np.asarray(res,dtype=float).reshape(-1,2)
def shape(slots,bits):
    i=0;ss=[]
    for s in slots:
        n=len(s.indices());mask=sum(1<<j for j,on in zip(s.indices(),bits[i:i+n],strict=True)if on);i+=n
        if mask:ss.append(Slot(s.key,mask,'0'*64))
    return tuple(ss)
def design(slots,width,seed):
    # Bound exact zero-sum residual coordinates: (d0,d1,-d0-d1).
    mats=[]
    for s in slots:
        a=s.columns(width,seed).reshape(width,-1,4);mats.append(np.stack((a[:,:,0]-a[:,:,2],a[:,:,1]-a[:,:,2]),axis=-1).reshape(width,-1))
    return np.column_stack(mats)if mats else np.empty((width,0))
def layout_key(ss,w,seed):return digest([w,seed,[(s.key,s.mask)for s in ss]])
class GeometryCache:
    def __init__(self,budget=2<<20,work=32<<20):
        self.budget=budget;self.work=work;self.entries=OrderedDict();self.bytes=0;self.stats=Counter()
    def get(self,ss,w,seed):
        k=layout_key(ss,w,seed);q=2*sum(s.mask.bit_count()for s in ss);cost=8*w*q*4+8*q*q*4
        require(cost<=self.work,'geometry work cap')
        if k in self.entries:
            a,dual,cond,pin=self.entries.pop(k)
            if pin==sha256(a+dual).digest():
                self.entries[k]=(a,dual,cond,pin);self.stats['hits']+=1
                return np.frombuffer(a,'<f8').reshape(w,q),np.frombuffer(dual,'<f8').reshape(q,w),cond
            self.bytes-=len(a)+len(dual)+96
        a=design(ss,w,seed);u,s,v=np.linalg.svd(a,full_matrices=False)
        require(len(s)==q and s[-1]>1e-12 and s[0]/s[-1]<=LIMIT,'unconditioned residual')
        cond=float(s[0]/s[-1]);dual=(v.T/s)@u.T;aa=a.astype('<f8').tobytes();dd=dual.astype('<f8').tobytes();size=len(aa)+len(dd)+96
        if size<=self.budget:
            while self.bytes+size>self.budget:
                _,(a0,b0,_,_)=self.entries.popitem(last=False);self.bytes-=len(a0)+len(b0)+96;self.stats['evictions']+=1
            self.entries[k]=(aa,dd,cond,sha256(aa+dd).digest());self.bytes+=size
        self.stats['builds']+=1;self.stats['peak_bytes']=max(self.stats['peak_bytes'],self.bytes)
        return a,dual,cond
    def accounting(self):return dict(self.stats,bytes=self.bytes,budget=self.budget,work=self.work,entries=len(self.entries))
def pack_meta(ids,levels,bits,policy):
    # Same exact representation in both carriers. Dictionary IDs can compress
    # run-length patterns; non-dictionary arms omit all-zero ID channel.
    bb=np.packbits(np.asarray(bits,np.uint8),bitorder='little').tobytes()
    raw=(ids if policy.shared else b'')+levels+bb
    zipd=zlib.compress(raw,9)
    return bytes((int(len(zipd)<len(raw)),))+(zipd if len(zipd)<len(raw)else raw)
def unpack_meta(meta,n,policy):
    require(type(meta)is bytes and len(meta)>=1 and meta[0]in (0,1),'metadata codec')
    size=(2 if policy.shared else 1)*n+(n+7)//8;raw=meta[1:]
    if meta[0]:
        z=zlib.decompressobj();raw=z.decompress(raw,size+1);require(z.eof and not z.unused_data and not z.unconsumed_tail,'overlong metadata')
    require(len(raw)==size,'metadata length')
    ids=raw[:n]if policy.shared else bytes(n);k=n if policy.shared else 0;levels=raw[k:k+n];bits=np.unpackbits(np.frombuffer(raw[k+n:],np.uint8),bitorder='little');require(not bits[n:].any()and all(l<64 for l in levels),'metadata bounds')
    return ids,levels,tuple(map(bool,bits[:n]))
def lattice_pack(sig,scale,bits):
    q=1<<bits;x=np.rint(np.asarray(sig)*scale*q)
    if not np.isfinite(x).all()or np.max(np.abs(x),initial=0.)>=2**62:return None
    x=x.astype(np.int64)
    size=next((k for k in range(1,9)if np.max(np.abs(x),initial=0)<2**(8*k-1)),8)
    raw=b''.join(int(v).to_bytes(size,'little',signed=True)for v in x)
    if size>1:shuffle=np.frombuffer(raw,np.uint8).reshape(-1,size).T.copy().tobytes()
    else:shuffle=raw
    z=zlib.compress(shuffle,9)
    return bytes((size,int(len(z)<len(raw))))+(z if len(z)<len(raw)else raw)
def lattice_unpack(payload,n,scale,bits):
    if len(payload)<2:return None
    size,mode=payload[:2]
    if not 1<=size<=8 or mode not in (0,1):return None
    raw=payload[2:]
    try:
        if mode:
            z=zlib.decompressobj();raw=z.decompress(raw,n*size+1)
            if not z.eof or z.unused_data or z.unconsumed_tail:return None
            if len(raw)!=n*size:return None
            raw=np.frombuffer(raw,np.uint8).reshape(size,n).T.copy().tobytes()
        if len(raw)!=n*size:return None
        return np.array([int.from_bytes(raw[i:i+size],'little',signed=True)for i in range(0,len(raw),size)],dtype=float)/(scale*(1<<bits))
    except (ValueError,zlib.error):return None
def page_wire(slots,w,mode,meta,payload,policy):
    return encode([w,mode,policy.wire(),[(s.key,hex(s.mask),s.proof)for s in slots],sha256(meta).hexdigest(),sha256(payload).hexdigest()])
@dataclass(frozen=True)
class Page:
    slots:tuple
    width:int
    mode:int
    meta:bytes
    payload:bytes
    seal:str
    def valid(self,policy,d):
        try:
            require(type(self.slots)is tuple and self.slots and len(self.slots)<=16 and all(valid_slot(s)for s in self.slots) and len({s.key for s in self.slots})==len(self.slots),'slots')
            n=sum(s.mask.bit_count()for s in self.slots);require(n<=policy.max_facets,'page limit')
            ids,levels,bits=unpack_meta(self.meta,n,policy);a=sum(bits);require(set(ids)<={0,*[i for i,_ in d]},'unknown basis')
            require(type(self.width)is int and self.width in ((0,256,512)if policy.carrier=='geo'else (0,)) and type(self.mode)is int and self.mode in (MODES+(LATTICE,)if policy.lattice_bits else MODES) and type(self.payload)is bytes,'codec')
            require((a==0 and self.width==0 and self.payload==b'' and self.mode==RAW)or(a>0 and (policy.carrier=='flat' or self.width and 2*a<=self.width)and len(self.payload)<=16*max(self.width,2*a)+256),'residual shape')
            return self.seal==sha256(page_wire(self.slots,self.width,self.mode,self.meta,self.payload,policy)).hexdigest()
        except (ValueError,TypeError,AttributeError,zlib.error):return False
    def metadata(self,policy):return unpack_meta(self.meta,sum(s.mask.bit_count()for s in self.slots),policy)
    def decode(self,policy,d,c=None):
        if not self.valid(policy,d):return None
        try:
            ids,levels,bits=self.metadata(policy);n=sum(bits);ss=shape(self.slots,bits);geo=policy.carrier=='geo';base={0:np.asarray(canonical(BASE,policy)),**{i:np.asarray(p)for i,p in d}};res=np.empty((0,2))
            if n:
                size=self.width if geo else 2*n
                raw=lattice_unpack(self.payload,size,np.sqrt(self.width)if geo else 1.,policy.lattice_bits)if self.mode==LATTICE else _unpack(self.payload,size,self.mode,np.sqrt(self.width)if geo else 1.)
                require(raw is not None and np.isfinite(raw).all(),'numeric payload')
                if geo:
                    a,inv,cond=(c or GeometryCache(0)).get(ss,self.width,policy.seed);r=inv@raw;require(np.max(np.abs(a@r-raw))<=TOL,'residual reconstruction')
                else:r=raw
                res=r.reshape(-1,2)
            result={};j=k=0
            for s in self.slots:
                rows=[]
                for i in s.indices():
                    v=np.array(base[ids[j]],copy=True)
                    if bits[j]:
                        x,y=res[k];v+=np.array((x,y,-x-y));k+=1
                    rows.append((i,levels[j],canonical(v,policy)));j+=1
                result[s.key]=Field(tuple(rows))
            require(j==len(ids)and k==n,'residual count');return result
        except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError,OverflowError,zlib.error):return None
def capture(slots,fields,policy,d,c=None):
    v=[_assignment(fields[s.key],d,policy)for s in slots];ids=b''.join(a[0]for a in v);levels=b''.join(a[1]for a in v);bits=tuple(b for a in v for b in a[2]);res=np.concatenate([a[3]for a in v],axis=0);n=sum(bits);meta=pack_meta(ids,levels,bits,policy)
    widths=(0,)if not n or policy.carrier=='flat'else tuple(w for w in (256,512)if 2*n<=w*.90)
    best=None
    for w in widths:
        if n and policy.carrier=='geo':
            try:a,_,cond=(c or GeometryCache(0)).get(shape(slots,bits),w,policy.seed)
            except ValueError:continue
            sig=a@res.ravel()
        else:sig=res.ravel()
        for mode in (MODES+(LATTICE,)if policy.lattice_bits else MODES) if n else (RAW,):
            payload=(lattice_pack(sig,np.sqrt(w)if w else 1.,policy.lattice_bits)if mode==LATTICE else _pack(sig,mode,np.sqrt(w)if w else 1.))if n else b''
            if payload is None:continue
            p=Page(slots,w,mode,meta,payload,sha256(page_wire(slots,w,mode,meta,payload,policy)).hexdigest());decoded=p.decode(policy,d,c)
            if decoded is not None and all(_same_field(decoded[s.key],fields[s.key]) and np.max(np.abs(values(decoded[s.key])-values(fields[s.key])),initial=0.)<=INTERNAL_TOL and (not policy.lattice_bits or decoded[s.key].rows==tuple((i,l,canonical(p,policy))for i,l,p in fields[s.key].rows)) for s in slots):
                cost=len(payload)+len(meta)+len(page_wire(slots,w,mode,meta,payload,policy))
                if best is None or (cost,w,mode)<best[0]:best=((cost,w,mode),p)
    return best[1]if best else None
def pack_slots(slots,fields,policy,d,c=None):
    if not slots:return ()
    p=capture(slots,fields,policy,d,c)
    if p is not None:return(p,)
    require(len(slots)>1,'unrecoverable exact residual slot')
    i=len(slots)//2;return pack_slots(slots[:i],fields,policy,d,c)+pack_slots(slots[i:],fields,policy,d,c)
def pages_for(slots,fields,policy,d,c=None):
    groups=defaultdict(list)
    for s in slots:groups[s.key[:5]+(s.key[6],)].append(s)
    pages=[]
    for _,ss in sorted(groups.items()):
        chunk=[];n=0
        for s in sorted(ss,key=lambda s:s.key):
            k=s.mask.bit_count()
            if chunk and (n+k>policy.max_facets or len(chunk)>=16):pages.extend(pack_slots(tuple(chunk),fields,policy,d,c));chunk=[];n=0
            chunk.append(s);n+=k
        if chunk:pages.extend(pack_slots(tuple(chunk),fields,policy,d,c))
    return tuple(pages)
def refs(pages,policy):
    use=Counter();anchors=Counter()
    for p in pages:
        ids,_,bits=p.metadata(policy)
        for i,b in zip(ids,bits,strict=True):
            if i:use[i]+=1;anchors[i]+=int(not b)
    return use,anchors
def m_header(policy,d,pages):
    return [policy.wire(),d,[(p.width,p.mode,p.seal,[(s.key,hex(s.mask),s.proof)for s in p.slots])for p in pages]]
@dataclass(frozen=True)
class Memory:
    owner:object
    policy:Policy
    epoch:int
    templates:tuple
    pages:tuple
    generation:str
    _index:object=field(repr=False,compare=False)
    @property
    def predicates(self):return self.policy.predicates
    def current(self):return self.owner._atlas.epoch==self.epoch
    def content_current(self):
        try:
            require(type(self.policy)is Policy and valid_dictionary(self.templates,self.policy)and type(self.pages)is tuple and all(type(p)is Page and p.valid(self.policy,self.templates)for p in self.pages),'M envelope')
            index={s.key:i for i,p in enumerate(self.pages)for s in p.slots};use,anchors=refs(self.pages,self.policy);ids={i for i,_ in self.templates}
            return len(index)==sum(len(p.slots)for p in self.pages)and dict(self._index)==index and ids==set(use)==set(anchors)and all(anchors[i]>0 for i in ids)and self.generation==digest(m_header(self.policy,self.templates,self.pages))
        except (ValueError,TypeError,AttributeError):return False
    @classmethod
    def assemble(cls,owner,policy,epoch,d,pages):
        pages=tuple(sorted(pages,key=lambda p:min(s.key for s in p.slots)));m=cls(owner,policy,epoch,d,pages,digest(m_header(policy,d,pages)),MappingProxyType({s.key:i for i,p in enumerate(pages)for s in p.slots}));require(m.content_current(),'malformed shared M');return m
    def wire(self):
        # Actual explicit byte-framed representation; dictionary uses 3
        # exact FP64 coordinates, never a lossy two-coordinate hash rebuild.
        h=encode(m_header(self.policy,(),self.pages));d=bytes((len(self.templates),))+b''.join(struct.pack('<B3d',i,*p)for i,p in self.templates)
        body=b''.join(struct.pack('<II',len(p.meta),len(p.payload))+p.meta+p.payload for p in self.pages)
        return struct.pack('<I',len(h))+h+d+body+self.generation.encode()+struct.pack('<Q',self.epoch)
    def allocation(self):
        db=1+25*len(self.templates);directory=len(encode(m_header(self.policy,(),self.pages)))+4+8*len(self.pages);meta=sum(len(p.meta)for p in self.pages);payload=sum(len(p.payload)for p in self.pages)
        use,anchors=refs(self.pages,self.policy)
        total=db+directory+meta+payload+72
        require(total==len(self.wire()),'wire framing accounting')
        return dict(dictionary=db,directory=directory,metadata=meta,payload=payload,total=total,pages=len(self.pages),entries=len(self.templates),geometry_width={str(w):sum(p.width==w for p in self.pages)for w in (0,256,512)},references=sum(use.values()),anchors=sum(anchors.values()))
