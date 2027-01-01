"""Selected exact direct read of authenticated *already issued* shared lattice M.
No proposal/candidate path, no hidden competitor omission, no unissued or
pending page acceptance. Exact selected source proof validates decoded rows;
full decode fallback uses actual same numeric M, never source substitution.
"""
from collections import defaultdict,Counter
from time import perf_counter_ns
import zlib
import numpy as np
from ..hkb.contract import require
from ..hkb.lattice import Field
from ..purple_shared_basis_jan01.codec import Page,BASE,canonical,shape,LATTICE,_unpack
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_integer_residual_jan01.decoder import Layout,IntegerCache,Q
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.certificate import validate_issue,proof
from .modular import SelectiveCache

def spectrum(page,l):
    require(type(page)is Page and page.width==l.width and l.n>0,'issued numeric spectrum');bound=2*l.n*Q
    if page.mode==LATTICE:
        raw=page.payload;require(len(raw)>=2 and 1<=raw[0]<=8 and raw[1]in(0,1),'exact lattice payload');size,mode=raw[:2];raw=raw[2:]
        if mode:
            z=zlib.decompressobj();raw=z.decompress(raw,l.width*size+1);require(z.eof and not z.unused_data and not z.unconsumed_tail and len(raw)==l.width*size,'exact lattice compressed shape');raw=np.frombuffer(raw,np.uint8).reshape(size,l.width).T.copy().tobytes()
        require(len(raw)==l.width*size,'exact lattice word length');words=[int.from_bytes(raw[i:i+size],'little',signed=True)for i in range(0,len(raw),size)];require(all(-bound<=v<=bound for v in words),'integer spectrum range');return np.array(words,dtype=np.int64)
    raw=_unpack(page.payload,l.width,page.mode,np.sqrt(page.width));require(raw is not None and np.isfinite(raw).all()and raw.shape==(l.width,),'numeric exact carrier signal');y=np.rint(np.asarray(raw)*np.sqrt(l.width)*Q);require(np.max(np.abs(y),initial=0)<=bound,'integer spectrum range');y=y.astype(np.int64);restored=y.astype(float)/(Q*np.sqrt(l.width));tol=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(raw),initial=0)));require(np.max(np.abs(restored-raw),initial=0)<=tol,'noninteger spectrum refused');return y

def selected_decode(page,policy,templates,keys,cache,pairs):
    require(type(page)is Page and policy.carrier=='geo'and policy.lattice_bits==40 and page.valid(policy,templates)and type(keys)is tuple and keys and len(set(keys))==len(keys),'exact issued selected page');wanted=set(keys);require(wanted<={s.key for s in page.slots},'foreign slot selection')
    ids,levels,bits=page.metadata(policy);n=sum(bits);coords=[];j=k=0
    for s in page.slots:
        for _ in s.indices():
            if bits[j]:
                if s.key in wanted:coords.extend((2*k,2*k+1))
                k+=1
            j+=1
    require(j==len(ids)and k==n,'exact residual index shape');res={}
    if coords:
        l=Layout.from_slots(shape(page.slots,bits),page.width,policy.seed);require(l.n==n,'residual layout mismatch');y=spectrum(page,l);x=cache.solve(l,y,tuple(coords),pairs);res=dict(zip(coords,x,strict=True))
    else:cache.stats['anchor_only_selected']+=1
    bases={0:np.asarray(canonical(BASE,policy)),**{i:np.asarray(p)for i,p in templates}};result={};j=k=0
    for s in page.slots:
        rows=[]
        for i in s.indices():
            if s.key in wanted:
                v=np.array(bases[ids[j]],copy=True)
                if bits[j]:
                    a,b=res[2*k]/Q,res[2*k+1]/Q;v+=np.array((a,b,-a-b))
                rows.append((i,levels[j],canonical(v,policy)))
            if bits[j]:k+=1
            j+=1
        if s.key in wanted:result[s.key]=Field(tuple(rows))
    require(j==len(ids)and k==n and set(result)==wanted,'selected residual count');return result

class SelectiveReader:
    def __init__(self,gate,budget=224<<10,mode='adjoint',fallback=True,total_budget=448<<10):
        require(type(gate)is PersistentSharedGate and type(gate.cache)is IntegerCache and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and type(fallback)is bool and type(total_budget)is int and gate.cache.budget+budget<=total_budget,'explicit authenticated shared lattice reader/cache budget')
        self.gate=gate;self.cache=SelectiveCache(budget,mode);self.fallback=fallback;self.total_budget=total_budget;self.stats=Counter()
    def read_batch(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        t=perf_counter_ns()
        try:validate_issue(x,already_current=True)
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['auth_refused']+=1;return tuple(('interference',None)for _ in keys)
        self.stats['auth_ns']+=perf_counter_ns()-t;self.stats['batches']+=1
        m=x.memory;groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if k in m._index:groups[m._index[k]].append((i,k))
        for pid,uses in groups.items():
            p=m.pages[pid];unique=tuple(dict.fromkeys(k for _,k in uses));self.stats['groups']+=1;self.stats['selected_slots']+=len(unique);self.stats['all_slots']+=len(p.slots)
            if not (id(p)in self.gate._page_pins and self.gate._page_pins[id(p)][0]is p and self.gate._page_pins[id(p)][1]==p.seal):
                self.stats['auth_refused']+=1
                for i,k in uses:out[i]=('interference',None)
                continue
            t=perf_counter_ns()
            try:f=selected_decode(p,m.policy,m.templates,unique,self.cache,self.gate.cache.pairs)
            except (ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError,OverflowError,zlib.error):
                self.stats['selective_refused']+=1;f=None
                if self.fallback:
                    f=p.decode(m.policy,m.templates,self.gate.cache);self.stats['full_fallback']+=1
            self.stats['decode_ns']+=perf_counter_ns()-t
            if f is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    t=perf_counter_ns();self.stats['source_proof_reads']+=1
                    try:proof(x,slots[k],f[k]);checked[k]=('recovered',f[k])
                    except (ValueError,TypeError,AttributeError,KeyError):checked[k]=('interference',None);self.stats['source_refused']+=1
                    self.stats['proof_ns']+=perf_counter_ns()-t
                out[i]=checked[k]
        if not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        return tuple(out)
    def accounting(self):return dict(self.stats,total_budget=self.total_budget,common=self.gate.cache.accounting(),selective=self.cache.accounting())
