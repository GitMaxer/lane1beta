"""Independent actual observed worlds; cue corruption never admitted to source."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,SPATIAL_EVENT
from ..hkb.relation_example import event
from ..hkb.lattice import Field
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.hybrid_benchmark import key
from .metric import Cue

def field(rng,facets,signature=None,offset=0):
    # Source generator has opaque identities and shared latent shape; not
    # used by cue matcher. Independent nuisance offsets across family.
    if signature is None:
        lev=rng.integers(16,47,len(facets));p=rng.dirichlet([5,5,5],len(facets))
    else:lev,p=signature
    return Field(tuple((int(i),int(np.clip(l+offset,0,63)),tuple(map(float,w)))for i,l,w in zip(facets,lev,p)))

def write_packet(w,g,f,place,revision=0):
    return event('obs-'+w,g,w,'sense','sensor',partition='fit',revision=revision,scope=place[0],context=place[1],time=place[2],version=SPATIAL_EVENT,before={},after={LABELS[i]:list(p)for i,l,p in f.rows},before_levels={},after_levels={LABELS[i]:l for i,l,p in f.rows})

def make(seed,n,regime):
    rng=np.random.default_rng(seed);ids=[f'entity-{i:03d}'for i in range(n)]
    b=KnowledgeBody('cue-'+str(seed),ids+['sensor','spare'],{'sense':('agent','patient')},deep_limit=4096)
    places={};receipts={};fields={};family=8
    for j,w in enumerate(ids):
        context=j//(n//4);place=('lab',f'context-{context}',7)
        # Common subset enables plausible hard negatives; mixed masks vary.
        count=8 if regime=='sparse'else 16 if regime=='dense'else(8,12,16,24)[j%4]
        facets=tuple(range(6))+tuple(sorted(map(int,rng.choice(np.arange(6,64),count-6,replace=False))))
        f=field(rng,facets,offset=int(rng.integers(-8,9)))
        if j==1:
            # Qualified exact duplicate: abstain, including unknown context.
            f=fields[ids[0]]
        receipts[w]=tuple(b.write(write_packet(w,g,f,place),expected_prior=None).receipt for g in ('red','blue'))
        k=key(w,place);verified=factual(b,_probe(k)).paired;assert verified.rows and verified.mask==f.mask
        fields[w]=verified;places[w]=place
    return b,fields,places,receipts

def panel(seed,fields,places,count,shift):
    rng=np.random.default_rng(seed+4812);ids=list(fields);out=[];contexts=tuple(sorted({p[1]for p in places.values()}))
    for j in range(count):
        family=('clean','noise','offset','offset_outlier','partial','absent','tie','wrong_role')[j%8]
        w=ids[int(rng.integers(2,len(ids)))];f=fields[w];p=places[w]
        if family=='tie':w=ids[0];f=fields[w];p=places[w]
        expected=key(w,p)if family not in ('absent','tie','wrong_role')else None
        if family=='absent':f=field(rng,tuple(i for i,_,_ in f.rows),offset=int(rng.integers(-8,9)))
        take=len(f.rows)if family in ('clean','tie')else max(3,int(len(f.rows)*(.4 if family=='partial'else .72)))
        chosen=sorted(map(int,rng.choice(len(f.rows),take,replace=False)))
        magnitude=0 if family in ('clean','tie')else .024 if family=='partial'else .04
        dl=int(rng.choice([-1,1])*rng.integers(7,15)) if family.startswith('offset') else 0
        dp=rng.normal(0,.065,3)if family.startswith('offset')else np.zeros(3);dp-=dp.mean()
        if shift:dl=int(dl*1.35);dp*=1.5;magnitude*=1.4
        rows=[]
        for h,z in enumerate(chosen):
            i,l,q=f.rows[z]
            x=np.array(q)+dp+rng.normal(0,magnitude,3);x=np.maximum(x,.001);x/=x.sum()
            lev=int(np.clip(l+dl+int(np.rint(rng.normal(0,magnitude*63))),0,63))
            if family=='offset_outlier' and h==0:x=rng.dirichlet([.5,.5,.5]);lev=int(rng.integers(64))
            if magnitude==0 and not dl:x=np.array(q);lev=l
            rows.append((i,lev,tuple(map(float,x))))
        locs=(p[1],)if j%3==0 else contexts
        role,to=('patient','agent')if family=='wrong_role'else('agent','patient')
        out.append((family,Cue('lab',locs,7,'sense',role,to,Field(tuple(rows))),expected))
    return out
