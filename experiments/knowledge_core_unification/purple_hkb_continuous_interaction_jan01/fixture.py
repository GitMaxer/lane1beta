"""Actual synthetic HKB source worlds with typed continuous two-axis context-core
drift. Generator never supplies hidden axis/basis or oracle to learner.
"""
from dataclasses import dataclass
from time import perf_counter
from hashlib import sha256
from itertools import combinations,product
from collections import Counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant,metadata_choose
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_mixed_transfer_jan01.fixture import MAPS
from ..purple_hkb_patch_bank_jan01.bank import ALL

@dataclass(slots=True)
class TypedBundle(Bundle):
    reserve:list
    support_plan:dict
    hidden_pair:tuple
    mode:str
    eligible_pool:list

def rot(th):return np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
def hashval(v):return int.from_bytes(sha256(str(v).encode()).digest()[:8],'big')/(2**64-1)

def matrix(w,f,cell,mode,pair,revision=0):
    """Continuous context blend conditional on two typed coordinates.
    Product/additive/full interaction controlled separately. Oracle values
    never exposed to candidate selection."""
    m=list(variant(w,f,'related'))
    if mode=='single':return tuple(m)
    if mode=='unrelated':m=list(w.oracle_matrices)
    k,j=pair;u=2*cell[k]/(SHAPE[k]-1)-1;v=2*cell[j]/(SHAPE[j]-1)-1
    r0=np.array(m[1],copy=True);base=r0[cell[1]];R=rot(.79+.31*revision)@base
    if mode in ('product','guard_hole','thin','unrelated'):a=.48+.34*u*v
    elif mode=='additive':a=.48+.16*(u+v)
    elif mode=='full':a=.48+.12*u+.09*v+.20*u*v
    elif mode=='single_axis':a=.48+.31*u
    elif mode=='arbitrary_pair':a=.1+.8*hashval((w.seed,k,j,cell[k],cell[j],'interaction-arbitrary',revision))
    elif mode=='triple':
        z=next(t for t in (2,3,4,5)if t not in pair);q=2*cell[z]/(SHAPE[z]-1)-1;a=.48+.34*u*v*q
    elif mode=='nonstationary':a=.1+.8*hashval((w.seed,tuple(cell),'interaction-nonstationary',revision))
    elif mode=='random':return tuple(m)
    else:raise ValueError(mode)
    assert 0<=a<=1;r0[cell[1]]=(1-a)*base+a*R;m[1]=r0;return tuple(m)

TRIPLES=tuple((0,a,b)for a,b in combinations((2,3,4,5),2))
def choose(pool,n,seed,stratify=False):
    """Metadata-only all phase×pair joint coverage. Predeclared primary
    phase×axis2×axis3 group, independent of hidden interaction pair."""
    rng=np.random.default_rng(seed);order=[pool[int(j)]for j in rng.permutation(len(pool))];picked=[];levels=Counter();triples=Counter();pairs=Counter()
    all_pairs=tuple(combinations(range(6),2))
    def score(z):
        return (sum(triples[(t,tuple(z[k]for k in t))]==0 for t in TRIPLES),
                sum(levels[(i,z[i])]==0 for i in range(6)),
                sum(pairs[(a,b,z[a],z[b])]==0 for a,b in all_pairs),
                -sum(triples[(t,tuple(z[k]for k in t))]for t in TRIPLES))
    def add(z):
        order.remove(z);picked.append(z)
        for k,v in enumerate(z):levels[(k,v)]+=1
        for a,b in all_pairs:pairs[(a,b,z[a],z[b])]+=1
        for t in TRIPLES:triples[(t,tuple(z[k]for k in t))]+=1
    if stratify:
        keys=list(product(range(2),range(4),range(4)))
        for _ in range(max(1,n//32)):
            for idx in rng.permutation(len(keys)):
                key=keys[int(idx)];cand=[z for z in order if(z[0],z[2],z[3])==key]
                if cand and len(picked)<n:add(max(cand,key=score))
    while len(picked)<n:
        if not order:raise ValueError('interaction metadata pool exhausted')
        add(max(order,key=score))
    return picked,order,{str(t):len({tuple(z[k]for k in t)for z in picked})for t in TRIPLES}

def build_typed(seed,fa,fb,mode,pair,budget='standard'):
    w=World(seed);f,c,gd=metadata_choose(seed,w.fit+w.cal,(8,16,16));h=w.held
    f=[s for s in f if slot(s.cell)!=0];c=[s for s in c if slot(s.cell)!=0];gd=[s for s in gd if slot(s.cell)!=0]
    used={s.cell for s in f+c+gd+h};pool=[tuple(map(int,z))for z in ALL if slot(z)==0 and tuple(z)not in used]
    nf,nc,ng=(72,72,72)if budget=='rich'else (24,64,64)if budget=='interaction'else (12,64,64)if budget=='sparse'else (16,64,64)
    if mode=='thin':nf=8
    meta={};raw={}
    for part,n,tag,partition,off in ((c,nc,'cal','validate',1),(gd,ng,'guard','validate',2),(f,nf,'fit','fit',3)):
        eligible=[z for z in pool if z[0]==0]if mode=='thin'and tag=='fit'else pool
        chosen,_,q=choose(eligible,n,seed+8307+off,tag!='fit'or budget=='rich');pool=[z for z in pool if z not in set(chosen)];meta[tag]=q;raw[tag]=chosen
        for z in chosen:
            a=Address(z,partition,f'interaction-{tag}-'+''.join(map(str,z)));part.append(author(w,a,DOMAINS[0],'structured'))
    dropped=[]
    if mode=='guard_hole':
        # Predeclared joint-support gap, all typed marginal categories can
        # remain represented. Reserve actual independent source identities,
        # no observed source until subsequent requested acquisition.
        a,b=pair;key=(0,1,1);dropped=[s for s in gd if slot(s.cell)==0 and(s.cell[0],s.cell[a],s.cell[b])==key]
        assert dropped
        gd=[s for s in gd if s not in dropped];spare=[z for z in pool if(z[0],z[a],z[b])!=key]
        rng=np.random.default_rng(seed+19341);assert len(spare)>=len(dropped)
        for j in rng.choice(len(spare),len(dropped),replace=False):
            z=spare[int(j)];a=Address(z,'validate','interaction-guard-hole-'+''.join(map(str,z)));gd.append(author(w,a,DOMAINS[0],'structured'))
    def make(s,part,tag):
        d=slot(s.cell)
        if d==0:return authored(w,s,matrix(w,fa,s.cell,mode,pair),'random'if mode=='random'else'related',part,tag)
        k=MAPS[0][d];m=variant(w,fa if k=='A'else fb if k=='B'else w.oracle_matrices,'related')
        return authored(w,s,m,'random'if k=='random'else'related',part,tag)
    f=[make(s,'fit','train')for s in f];c=[make(s,'validate','train')for s in c];gd=[make(s,'validate','guard')for s in gd];h=[make(s,'validate','held')for s in h];reserve=[make(s,'validate','guard-reserve')for s in dropped]
    full=f+c+gd+h+reserve;assert len({s.cell for s in full})==len(full)
    eligible=[tuple(map(int,z))for z in ALL if slot(z)==0 and tuple(z)not in {s.cell for s in full}]if mode=='arbitrary_pair'and budget=='rich'else []
    def ids(p):return [f'w{seed}-pair-support-{p}-'+''.join(map(str,z))+f'-{j}'for z in eligible for j in range(4)]
    t=perf_counter();o=KnowledgeBody(f'interaction-target-{seed}',[i for s in f+c for i in s.ids]+ids('fit'),SCHEMA,deep_limit=4096)
    w.install(o,f,(0,1,2),f'w{seed}-fit');w.install(o,c,(0,1,2),f'w{seed}-cal');PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f'interaction-guard-{seed}',[i for s in gd+reserve for i in s.ids]+ids('guard'),SCHEMA,deep_limit=4096)
    w.install(q,gd,(0,1,2),f'w{seed}-guard-cal');PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f'interaction-prefix-{seed}',[i for s in h for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f'interaction-truth-{seed}',[i for s in h for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,h,(0,1),f'w{seed}-held-prefix');w.install(w.truth,h,(2,),f'w{seed}-held-truth');w.held=h
    return TypedBundle(w,g,f,c,h,gg,gd,build_ms,guard_ms,tuple(sorted(g.tape._groups)),reserve,meta,pair,mode,eligible)

def reserve_ops(w,s,revision=0,final=False):
    prefix=f'w{w.seed}-interaction-guard-reserve';ops=[]
    for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
        if final and j!=2:continue
        for grp in ('red','blue'):
            if final and grp!='red':continue
            p=paired(s.tag+'-event-'+str(j),prefix+'-'+grp,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j),revision=revision)
            ops.append(Write(p,None if revision==0 else revision-1))
    return ops
