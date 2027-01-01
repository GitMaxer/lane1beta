"""Actual source pair laws, independent complete per-category measurement
allocation from source-prior design metadata only. Held coordinates reserved
first, before fit allocation and before any response authoring. Hidden pair
regime is fixture authority; selection receives declared measurement axes only.
"""
from dataclasses import dataclass
from time import perf_counter
from itertools import product
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant,metadata_choose
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_mixed_transfer_jan01.fixture import MAPS
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_continuous_interaction_jan01.fixture import matrix as pair_matrix,rot,hashval

@dataclass(slots=True)
class PairBundle(Bundle):
    allocation:dict
    hidden_pair:tuple
    mode:str
    reserve_guard:tuple

def matrix(w,f,cell,mode,pair,revision=0):
    if mode not in ('rank2','rank3','rank4'):return pair_matrix(w,f,cell,mode,pair,revision)
    m=list(variant(w,f,'related'));r0=np.array(m[1],copy=True);base=r0[cell[1]];k,j=pair;z=(cell[k],cell[j]);r=int(mode[-1]);weights=np.array([.05+.19*hashval((w.seed,z,t,revision,'direct-pair'))for t in range(r)])
    mats=(rot(.79+.17*revision)@base,rot(-.67+.12*revision)@base,np.diag([1.,-1.])@base,np.array([[0.,1.],[1.,0.]])@base)
    if weights.sum()>1.:raise ValueError("invalid author mixture")
    r0[cell[1]]=(1-weights.sum())*base+sum(weights[i]*mats[i]for i in range(r));m[1]=r0;return tuple(m)

def allocate(lib,pair,seed,fit_per_phase=3,trials=256,thin=False,guard_hole=False):
    """Fixed disjoint metadata allocation. Each of 16 categories has 8
    suffix tuples per phase. Reserve one randomly chosen held coordinate in
    each phase first. Allocate fit2/3, cal2, guard2 per phase from remainder.
    Score min rowspace singular ratio over both source priors and partitions.
    No outcomes or held labels are supplied. Finite stress, not prevalence."""
    if not (len(pair)==2 and len(set(pair))==2 and all(0<=a<len(SHAPE) and SHAPE[a]==4 for a in pair) and fit_per_phase in (2,3)):raise ValueError("invalid typed pair allocation")
    rng=np.random.default_rng(seed);cells=np.asarray([z for z in ALL if slot(z)==0]);D=[design(lib,f,cells)for f in range(lib.n)];out={k:[]for k in ('fit','cal','guard','held')};metrics=[]
    for key in product(range(4),repeat=2):
        idx=np.flatnonzero((cells[:,pair[0]]==key[0])&(cells[:,pair[1]]==key[1]));p=[idx[cells[idx,0]==i]for i in range(2)]
        if len(p[0])!=8 or len(p[1])!=8:raise ValueError("invalid phase category capacity")
        # Preregistered held addresses independent of conditioning objective.
        held=[int(p[i][rng.integers(len(p[i]))])for i in range(2)];p=[v[v!=held[i]]for i,v in enumerate(p)];best=None
        for _ in range(trials):
            v=[rng.permutation(q)for q in p];sets=[np.concatenate((a[:fit_per_phase],b[:fit_per_phase]))for a,b in [(v[0],v[1])]]
            sets+=[np.concatenate((v[0][fit_per_phase:fit_per_phase+2],v[1][fit_per_phase:fit_per_phase+2])),np.concatenate((v[0][fit_per_phase+2:fit_per_phase+4],v[1][fit_per_phase+2:fit_per_phase+4]))]
            cond=[]
            for dd in D:
                for s in sets:
                    sv=np.linalg.svd(dd[s],compute_uv=False);cond.append(float(sv[-1]/sv[0])if len(sv)==4 and sv[0]else 0.)
            score=(min(cond),sum(np.log(np.maximum(cond,1e-30))))
            if best is None or score>best[0]:best=(score,sets,cond)
        score,sets,cond=best
        for name,s in zip(('fit','cal','guard'),sets):out[name]+=list(map(tuple,cells[s]))
        out['held']+=list(map(tuple,cells[held]));metrics.append(dict(category=list(key),min_condition=score[0],conditions=cond))
    if thin:
        # Explicit independent fit support insufficiency in category(0,0),
        # remove all phase1 rows there before authoring; no label selection.
        out['fit']=[z for z in out['fit']if not(z[pair[0]]==0 and z[pair[1]]==0 and z[0]==1)]
    reserve_guard=[]
    if guard_hole:
        reserve_guard=[z for z in out['guard']if z[pair[0]]==0 and z[pair[1]]==0 and z[0]==1]
        out['guard']=[z for z in out['guard']if z not in reserve_guard]
    flat=sum(out.values(),[])
    if len(flat)!=len(set(flat)):raise ValueError("overlapping source allocation")
    return out,dict(pair=list(pair),fit_per_phase=fit_per_phase,metadata_trials=trials,held_reserved_first=True,counts={k:len(v)for k,v in out.items()},conditions=metrics,min_condition=min(m['min_condition']for m in metrics),unused=256-len(flat),thin=thin,guard_hole=guard_hole,reserve_guard=reserve_guard)

def build(seed,fa,fb,lib,mode,hidden_pair,measured_pair,fit_per_phase=3):
    w=World(seed);f,c,gd=metadata_choose(seed,w.fit+w.cal,(8,16,16));h=w.held
    f=[s for s in f if slot(s.cell)!=0];c=[s for s in c if slot(s.cell)!=0];gd=[s for s in gd if slot(s.cell)!=0];h=[s for s in h if slot(s.cell)!=0]
    t=perf_counter();coords,meta=allocate(lib,measured_pair,seed+8307,fit_per_phase,thin=mode=='thin',guard_hole=mode=='guard_hole');meta['wall_ms']=(perf_counter()-t)*1000
    for name,p,part in [('fit',f,'fit'),('cal',c,'validate'),('guard',gd,'validate'),('held',h,'validate')]:
        for z in coords[name]:p.append(author(w,Address(tuple(map(int,z)),part,f'direct-pair-{name}-'+''.join(map(str,z))),DOMAINS[0],'structured'))
    def make(s,part,tag):
        d=slot(s.cell)
        if d==0:return authored(w,s,matrix(w,fa,s.cell,mode,hidden_pair),'related',part,tag)
        k=MAPS[0][d];m=variant(w,fa if k=='A'else fb if k=='B'else w.oracle_matrices,'related');return authored(w,s,m,'random'if k=='random'else'related',part,tag)
    f=[make(s,'fit','train')for s in f];c=[make(s,'validate','train')for s in c];gd=[make(s,'validate','guard')for s in gd];h=[make(s,'validate','held')for s in h];full=f+c+gd+h
    if len({s.cell for s in full})!=len(full):raise ValueError("overlapping actual partitions")
    t=perf_counter();o=KnowledgeBody(f'direct-pair-target-{seed}',[i for s in f+c for i in s.ids],SCHEMA,deep_limit=4096);w.install(o,f,(0,1,2),f'w{seed}-fit');w.install(o,c,(0,1,2),f'w{seed}-cal');PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f'direct-pair-guard-{seed}',[i for s in gd for i in s.ids]+[f'w{seed}-guard-acquire-direct-pair-'+''.join(map(str,z))+f'-{j}'for z in meta['reserve_guard']for j in range(4)],SCHEMA,deep_limit=4096);w.install(q,gd,(0,1,2),f'w{seed}-guard-cal');PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f'direct-pair-prefix-{seed}',[i for s in h for i in s.ids],SCHEMA,deep_limit=2048);w.truth=KnowledgeBody(f'direct-pair-truth-{seed}',[i for s in h for i in s.ids],SCHEMA,deep_limit=2048);w.install(w.prefix,h,(0,1),f'w{seed}-held-prefix');w.install(w.truth,h,(2,),f'w{seed}-held-truth');w.held=h
    return PairBundle(w,g,f,c,h,gg,gd,build_ms,guard_ms,tuple(sorted(g.tape._groups)),meta,hidden_pair,mode,tuple(meta['reserve_guard']))
