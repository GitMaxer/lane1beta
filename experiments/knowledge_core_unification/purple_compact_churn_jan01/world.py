"""Preregistered severe churn: balanced active capacity and shifting contexts."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import record,report
from ..hkb.contract import Observation,encode
from ..hkb.hybrid_benchmark import key
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke

CYCLES=18
@dataclass(frozen=True)
class Spec:
    label:str
    instructions:tuple
    affected:tuple
    def wire(self):
        return [self.label,[(kind,p.hex()if kind=='write'else p,prior)for kind,p,prior in self.instructions],self.affected]
    def ops(self,body):
        return tuple(Write(p,prior)if kind=='write'else Revoke(_receipt(body._active[p][0]))for kind,p,prior in self.instructions)


def world(seed,n,regime):
    rng=np.random.default_rng(seed);ids=[f'datum-{i:04}'for i in range(n)];new=[f'new-{i:03}'for i in range(2*CYCLES)];b=KnowledgeBody('severe-churn-'+regime,ids+new+['duplicate','sensor'],{'sense':('agent','patient')},deep_limit=4096);states={};places={};active={}
    for i,w in enumerate(ids):
        count=(8,16,24,40,56,64)[i%6]if regime=='dense'else(1,3,7,9,13,16)[i%6]
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) if i%2 else tuple(map(float,np.eye(3)[i%3]))for j in rng.choice(64,count,replace=False)};place=('lab',f'context-{i//6:03}',7);src='obs-'+w;record(b,src,w,state,place=place);states[w]=state;places[w]=place;active[w]=(src,0)
    w='duplicate';states[w]=dict(states[ids[0]]);places[w]=places[ids[0]];record(b,'obs-'+w,w,states[w],place=places[w]);active[w]=('obs-'+w,0)
    return b,states,places,active


def preregister(seed,n,regime):
    b,states,places,active=world(seed,n,regime);rng=np.random.default_rng(seed+781);context=sorted({p[1]for p in places.values()});all_places=dict(places);specs=[]
    def write(src,w,state,place,revision,prior,groups=('red','blue')):
        return tuple(('write',report(src,g,w,state,revision=revision,place=place),prior)for g in groups)
    def revoke(w):
        src,rev=active[w];return tuple(('revoke',Observation.parse(report(src,g,w,states[w],revision=rev,place=places[w]),b.parameters).source,None)for g in ('red','blue'))
    def replacement(state):
        old=list(state.values());indices=rng.choice(64,len(old),replace=False);return {int(j):(p[1],p[2],p[0])for j,p in zip(indices,old)}
    for cycle in range(CYCLES):
        # Hot region alternates at each six-cycle block. Select cold addresses
        # by predeclared metadata only; two moved slots preserve cardinality.
        hot=context[(cycle//6*(len(context)//3))%len(context)];place=('lab',hot,7)
        candidates=sorted(w for w in active if w!='duplicate'and places[w][1]!=hot)
        a,bvict=[candidates[int(i)]for i in rng.choice(len(candidates),2,replace=False)];sa=dict(states[a]);sb=dict(states[bvict]);pa=places[a];pb=places[bvict]
        specs.append(Spec(f'{cycle:02d}-revoke-a',revoke(a),(key(a,pa),)));del active[a]
        w=f'new-{cycle*2:03}';state=replacement(sa);src='obs-'+w;specs.append(Spec(f'{cycle:02d}-acquire',write(src,w,state,place,0,None),(key(w,place),)));states[w]=state;places[w]=place;all_places[w]=place;active[w]=(src,0)
        opts=sorted(x for x in active if x not in ('duplicate',bvict,w));x,y=[opts[int(i)]for i in rng.choice(len(opts),2,replace=False)]
        src,rev=active[x];state=dict(states[x])
        if cycle%2==0 and len(state)<64:state[next(j for j in range(64)if j not in state)]=(.2,.3,.5)
        elif len(state)>1:del state[sorted(state)[-1]]
        else:state={j:(p[1],p[2],p[0])for j,p in state.items()}
        specs.append(Spec(f'{cycle:02d}-mask-revise',write(src,x,state,places[x],rev+1,rev),(key(x,places[x]),)));states[x]=state;active[x]=(src,rev+1)
        src,rev=active[y];state={j:(p[2],p[0],p[1])for j,p in states[y].items()};specs.append(Spec(f'{cycle:02d}-value-revise',write(src,y,state,places[y],rev+1,rev),(key(y,places[y]),)));states[y]=state;active[y]=(src,rev+1)
        w=f'new-{cycle*2+1:03}';state=replacement(sb);src='obs-'+w;states[w]=state;places[w]=place;all_places[w]=place
        specs.append(Spec(f'{cycle:02d}-single-witness',write(src,w,state,place,0,None,('red',)),(key(w,place),)))
        specs.append(Spec(f'{cycle:02d}-qualify',write(src,w,state,place,0,None,('blue',)),(key(w,place),)));active[w]=(src,0)
        specs.append(Spec(f'{cycle:02d}-revoke-b',revoke(bvict),(key(bvict,pb),)));del active[bvict]
        assert len(active)==n+1
    keys=tuple(key(w,p)for w,p in sorted(all_places.items()))+(key('duplicate',('lab','absent',7)),)
    pin=sha256(encode([s.wire()for s in specs])).hexdigest();return specs,keys,pin
