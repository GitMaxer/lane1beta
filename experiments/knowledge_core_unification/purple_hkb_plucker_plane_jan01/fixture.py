"""Actual synthetic HKB source worlds with typed continuous context-core
drift. Generator never supplies hidden axis/basis or oracle to learner.
"""
from dataclasses import dataclass,replace
from time import perf_counter
from hashlib import sha256
from itertools import combinations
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
    hidden_axis:int
    mode:str

def rot(th):return np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
def hashval(v):return int.from_bytes(sha256(str(v).encode()).digest()[:8],'big')/(2**64-1)

def matrix(w,f,cell,mode,axis,revision=0):
    """Convex blends of context matrices keep actual mixture valid.
    Source core geometry remains anchored to independent family, while
    context changes continuously as a typed history coordinate."""
    m=list(variant(w,f,'related'))
    if mode=='single':return tuple(m)
    if mode=='unrelated':m=list(w.oracle_matrices)
    z=cell[axis];h=SHAPE[axis];r0=np.array(m[1],copy=True);base=r0[cell[1]]
    R=rot(.79+.31*revision)@base;S=rot(-.67+.12*revision)@base
    if mode in ('ordinal','guard_hole','thin','unrelated'):
        a=.15+.64*z/max(1,h-1);b=0.
    elif mode=='geometry':
        a=.22+.17*float(f[axis][z,0,0]);b=.25+.17*float(f[axis][z,1,0])
    elif mode=='arbitrary':
        a=.1+.8*hashval((w.seed,axis,z,'typed-arbitrary',revision));b=0.
    elif mode=='nonstationary':
        a=.1+.8*hashval((w.seed,tuple(cell),'typed-nonstationary',revision));b=0.
    elif mode=='random':return tuple(m)
    else:raise ValueError(mode)
    assert a>=0 and b>=0 and a+b<=1
    r0[cell[1]]=(1-a-b)*base+a*R+b*S;m[1]=r0;return tuple(m)

def choose(pool,n,seed):
    """Metadata-only broad support, no hidden modulation axis priority."""
    rng=np.random.default_rng(seed);order=[pool[int(j)]for j in rng.permutation(len(pool))];picked=[];levels=Counter();pairs=Counter()
    all_pairs=tuple(combinations(range(6),2));phase_pairs=tuple((0,k)for k in (2,3,4,5))
    def score(z):
        return (sum(pairs[(a,b,z[a],z[b])]==0 for a,b in phase_pairs),
                sum(levels[(i,z[i])]==0 for i in range(6)),
                sum(pairs[(a,b,z[a],z[b])]==0 for a,b in all_pairs),
                -sum(pairs[(a,b,z[a],z[b])]for a,b in phase_pairs))
    for _ in range(n):
        if not order:raise ValueError('typed metadata pool exhausted')
        z=max(order,key=score);order.remove(z);picked.append(z)
        for i,k in enumerate(z):levels[(i,k)]+=1
        for a,b in all_pairs:pairs[(a,b,z[a],z[b])]+=1
    return picked,order,{str((a,b)):len({(z[a],z[b])for z in picked})for a,b in phase_pairs}

def build_typed(seed,fa,fb,mode,axis,budget='standard',exact_prior=None):
    w=World(seed);true_line=None
    if mode in ('exact_line','exact_plane'):
        # Controlled high-precision actual source author uses a pinned
        # prior's design with an independently seeded hidden rank1 line.
        # Neither coefficient nor modulation axis delivered to learner.
        assert exact_prior is not None
        from ..purple_hkb_triple_route_jan01.routes import all_cells
        rng=np.random.default_rng(seed+92017)
        if mode=='exact_plane':
            from .incidence import Candidate,predict
            theta=np.r_[rng.normal(size=12)*.1,.31,-.42];anchors=(0,1,2);size=12
        else:
            from ..purple_hkb_plucker_line_jan01.incidence import Candidate,predict
            theta=np.r_[rng.normal(size=8)*.1,.31,-.42];anchors=(0,1);size=8
        true_line=Candidate(0,axis,anchors,theta.astype('<f8').tobytes(),1e-12)
        scale=max(1.,np.max(np.abs(predict(exact_prior,true_line,all_cells(0))-.5))/.31);theta[:size]/=scale
        true_line=Candidate(0,axis,anchors,theta.astype('<f8').tobytes(),1e-12)
    f,c,gd=metadata_choose(seed,w.fit+w.cal,(8,16,16));h=w.held
    f=[s for s in f if slot(s.cell)!=0];c=[s for s in c if slot(s.cell)!=0];gd=[s for s in gd if slot(s.cell)!=0]
    used={s.cell for s in f+c+gd+h};pool=[tuple(map(int,z))for z in ALL if slot(z)==0 and tuple(z)not in used]
    nf,nc,ng=(48,48,48)if budget=='dense'else(24,40,40)if budget=='rich'else (15,32,32)if budget=='plane_sparse'else(12,32,32)if budget=='sparse'else (16,32,32)
    if mode=='thin':nf=8
    meta={};raw={}
    for part,n,tag,partition,off in ((c,nc,'cal','validate',1),(gd,ng,'guard','validate',2),(f,nf,'fit','fit',3)):
        eligible=[z for z in pool if z[0]==0]if mode=='thin'and tag=='fit'else pool
        chosen,_,q=choose(eligible,n,seed+8307+off);pool=[z for z in pool if z not in set(chosen)];meta[tag]=q;raw[tag]=chosen
        for z in chosen:
            a=Address(z,partition,f'continuous-{tag}-'+''.join(map(str,z)));part.append(author(w,a,DOMAINS[0],'structured'))
    dropped=[]
    if mode=='guard_hole':
        # Predeclared joint-support gap, all typed marginal categories can
        # remain represented. Reserve actual independent source identities,
        # no observed source until subsequent requested acquisition.
        key=(0,1);dropped=[s for s in gd if slot(s.cell)==0 and(s.cell[0],s.cell[axis])==key]
        assert dropped
        gd=[s for s in gd if s not in dropped];spare=[z for z in pool if(z[0],z[axis])!=key]
        rng=np.random.default_rng(seed+19341);assert len(spare)>=len(dropped)
        for j in rng.choice(len(spare),len(dropped),replace=False):
            z=spare[int(j)];a=Address(z,'validate','continuous-guard-hole-'+''.join(map(str,z)));gd.append(author(w,a,DOMAINS[0],'structured'))
    def make(s,part,tag):
        d=slot(s.cell)
        if d==0 and mode in ('exact_line','exact_plane'):
            x=authored(w,s,variant(w,fa,'related'),'related',part,tag)
            alpha=float(predict(exact_prior,true_line,np.asarray([s.cell]))[0]);p=np.asarray(x.states[2][8]);q=dict(x.states[3]);q[8]=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
            return replace(x,states=x.states[:3]+(q,))
        if d==0:return authored(w,s,matrix(w,fa,s.cell,mode,axis),'random'if mode=='random'else'related',part,tag)
        k=MAPS[0][d];m=variant(w,fa if k=='A'else fb if k=='B'else w.oracle_matrices,'related')
        return authored(w,s,m,'random'if k=='random'else'related',part,tag)
    f=[make(s,'fit','train')for s in f];c=[make(s,'validate','train')for s in c];gd=[make(s,'validate','guard')for s in gd];h=[make(s,'validate','held')for s in h];reserve=[make(s,'validate','guard-reserve')for s in dropped]
    full=f+c+gd+h+reserve;assert len({s.cell for s in full})==len(full)
    t=perf_counter();o=KnowledgeBody(f'continuous-target-{seed}',[i for s in f+c for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(o,f,(0,1,2),f'w{seed}-fit');w.install(o,c,(0,1,2),f'w{seed}-cal');PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f'continuous-guard-{seed}',[i for s in gd+reserve for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(q,gd,(0,1,2),f'w{seed}-guard-cal');PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f'continuous-prefix-{seed}',[i for s in h for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f'continuous-truth-{seed}',[i for s in h for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,h,(0,1),f'w{seed}-held-prefix');w.install(w.truth,h,(2,),f'w{seed}-held-truth');w.held=h
    return TypedBundle(w,g,f,c,h,gg,gd,build_ms,guard_ms,tuple(sorted(g.tape._groups)),reserve,meta,axis,mode)

def reserve_ops(w,s,revision=0,final=False):
    prefix=f'w{w.seed}-continuous-guard-reserve';ops=[]
    for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
        if final and j!=2:continue
        for grp in ('red','blue'):
            if final and grp!='red':continue
            p=paired(s.tag+'-event-'+str(j),prefix+'-'+grp,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j),revision=revision)
            ops.append(Write(p,None if revision==0 else revision-1))
    return ops
