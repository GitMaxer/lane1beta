"""Fresh source-qualified worlds with deliberately observationally aliased cues."""
from dataclasses import dataclass
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_compact_relational_cue_jan01.world import field,write_packet
from ..purple_compact_relational_cue_jan01.metric import Cue,vector

@dataclass(frozen=True)
class SensorCue:
    cue:Cue
    # Independently measured reference pairs, no target IDs or truth labels.
    # This is untrusted query metadata, not owner/source provenance.
    references:tuple
    def wire(self):return (self.cue.wire(),self.references)

def shifted(f,dl,dp,rng=None,noise=0,subset=None,outlier=False):
    rows=[]
    for h,(i,l,p)in enumerate(f.rows):
        if subset is not None and h not in subset:continue
        v=np.asarray(p)+dp+(rng.normal(0,noise,3)if rng is not None and noise else 0)
        v=np.maximum(v,.001);v/=v.sum()
        lev=int(np.clip(l+dl+(np.rint(rng.normal(0,noise*63))if rng is not None and noise else 0),0,63))
        if outlier and not rows:v=rng.dirichlet([.5,.5,.5]);lev=int(rng.integers(64))
        rows.append((i,lev,tuple(map(float,v))))
    return Field(tuple(rows))

def make(seed,n,regime,alias_fraction):
    rng=np.random.default_rng(seed);ids=[f'entity-{i:03d}'for i in range(n)]
    b=KnowledgeBody('adaptive-cue-'+str(seed),ids+['sensor','spare'],{'sense':('agent','patient')},deep_limit=4096)
    places={};receipts={};fields={};aliases={};cut=int(n*alias_fraction)//2*2
    for j,w in enumerate(ids):
        context=j//(n//4);place=('lab',f'context-{context}',7)
        count=8 if regime=='sparse'else 20 if regime=='dense'else(8,12,16,24)[j%4]
        facets=tuple(range(6))+tuple(sorted(map(int,rng.choice(np.arange(6,64),count-6,replace=False))))
        f=field(rng,facets,offset=int(rng.integers(-5,6)))
        if j==1:f=fields[ids[0]];aliases[w]=ids[0];aliases[ids[0]]=w
        elif 3<=j<cut and j%2==1:
            prev=ids[j-1];base=fields[prev];delta=int(rng.choice([-1,1])*rng.integers(6,12));dp=rng.normal(0,.035,3);dp-=dp.mean()
            f=shifted(base,delta,dp,rng,0.008 if j%4 else .0);aliases[w]=prev;aliases[prev]=w
        receipts[w]=tuple(b.write(write_packet(w,g,f,place),expected_prior=None).receipt for g in ('red','blue'))
        k=key(w,place);verified=factual(b,_probe(k)).paired;assert verified.rows and verified.mask==f.mask
        fields[w]=verified;places[w]=place
    return b,fields,places,receipts,aliases

def references(rng,dl,dp,style,shift):
    if style=='missing':return ()
    # Reference baseline and current observations are independently measured
    # neutral probes. No entity-specific data, no encoded target truth.
    out=[];count=2 if style=='weak'else 5;noise=.016*(1.9 if shift else 1)
    for j in range(count):
        ref=np.array((.48,.30,.34,.36))+rng.normal(0,.02,4);ref[1:]=np.maximum(ref[1:],.05);ref[1:]/=ref[1:].sum()
        # Real reported reference drift only approximates nuisance; corrupted
        # channel can have coherent wrong offset, not just independent noise.
        d=np.array((dl/63.,*dp))+rng.normal(0,noise,4)
        if style=='corrupt':d+=np.array((.18,-.09,.04,.05))
        current=ref+d;current[0]=np.clip(current[0],0,1);current[1:]=np.maximum(current[1:],.001);current[1:]/=current[1:].sum()
        out.append((tuple(map(float,ref)),tuple(map(float,current))))
    return tuple(out)

FAMILIES=('clean','noise','offset','offset_outlier','partial','alias_known','absent','alias_absent','clone_absent','tie','wrong_role','reference_corrupt')
def panel(seed,fields,places,aliases,count,shift):
    rng=np.random.default_rng(seed+5823);ids=list(fields);contexts=tuple(sorted({p[1]for p in places.values()}));normal=[x for x in ids if x not in aliases];alias_ids=[w for w in aliases if w not in ids[:2]] or normal
    rows=[]
    for j in range(count):
        family=FAMILIES[j%len(FAMILIES)];w=(alias_ids if family in ('alias_known','alias_absent')else normal)[int(rng.integers(len(alias_ids if family in ('alias_known','alias_absent')else normal)))]
        if family=='tie':w=ids[0]
        f=fields[w];p=places[w];expected=key(w,p)if family not in ('absent','alias_absent','clone_absent','tie','wrong_role')else None
        if family=='absent':f=field(rng,tuple(i for i,_,_ in f.rows),offset=int(rng.integers(-8,9)))
        # Novel absent with geometry indistinguishable or nearly so:
        # only observations differ in source identity, deliberately unobservable.
        if family=='alias_absent':
            f=shifted(f,int(rng.choice([-1,1])*rng.integers(7,15)),np.zeros(3),rng,.006)
        if family=='clone_absent':pass
        take=len(f.rows)if family in ('clean','tie','clone_absent')else max(3,int(len(f.rows)*(.36 if family=='partial'else .72)))
        chosen=set(map(int,rng.choice(len(f.rows),take,replace=False)))
        magnitude=0 if family in ('clean','tie','clone_absent')else .024 if family=='partial'else .04
        dl=int(rng.choice([-1,1])*rng.integers(7,15)) if family in ('offset','offset_outlier','alias_known','reference_corrupt')else 0
        dp=rng.normal(0,.065,3)if dl else np.zeros(3);dp-=dp.mean()
        if shift:dl=int(dl*1.35);dp*=1.5;magnitude*=1.4
        cue=shifted(f,dl,dp,rng,magnitude,chosen,outlier=family=='offset_outlier')
        locs=(p[1],)if j%3==0 else contexts;role,to=('patient','agent')if family=='wrong_role'else('agent','patient')
        # Missing/corrupt references occur independently on ordinary queries.
        style='corrupt'if family=='reference_corrupt'or j%17==0 else 'missing'if j%7==0 else 'weak'if j%11==0 else'good'
        refs=references(rng,dl,dp,style,shift)
        rows.append((family,SensorCue(Cue('lab',locs,7,'sense',role,to,cue),refs),expected,style))
    return rows
