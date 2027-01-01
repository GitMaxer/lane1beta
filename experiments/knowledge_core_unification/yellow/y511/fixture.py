"""Predeclared same positive support different continuous source-owned HKB facts.
No held outcome or native branch map used to choose weights."""
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import record,ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y466.capture import key

FACETS=(8,17,35,43)
NAMES=('held-0','held-1')
PERM=(1,0,2)

def swap_values(a):
 """Diagnostic amplitude swap, never a current genuine physical receipt."""
 v=np.asarray(a,float).copy().reshape(64,4)
 for f in FACETS:v[f,:3]=np.asarray(v[f,:3])[list(PERM)]
 return v.ravel()

def fixture(seed):
 rng=np.random.default_rng(seed+51100)
 # Ensure all three poles positive with margin from zero, no rejection
 # sampling/selection of field angular separation by downstream evidence.
 A={i:tuple(map(float,.05+.85*rng.dirichlet(np.ones(3)))) for i in FACETS}
 B={i:tuple(A[i][j] for j in PERM) for i in FACETS}
 states=dict(zip(NAMES,(A,B),strict=True));answers=np.random.default_rng(seed+123).permutation(['copper','marble','velvet','amber'])[:2].tolist();sources=[];fits=[];held=[]
 body=KnowledgeBody('measurement',[*NAMES,'sensor'],{'sense':ROLES});record(body,'obs-'+NAMES[0],NAMES[0],A);m=Memory.acquire(body,('sense',),width=256,seed=seed)
 for phase,n,ans in zip('AB',NAMES,answers,strict=True):
  fp=(f'Record the measurement of source {n}.',f'Store the measurement of source {n}.');hp=(f'Report the measurement of source {n}.',f'What measurement was recorded for source {n}?');sources.append(dict(id=n,phase=phase,fit=fp,held=hp,answer=ans))
  for j,p in enumerate(fp):fits.append(dict(id=n+'-fit'+str(j),source=n,phase=phase,train=p,test=p,answer=ans))
  for j,p in enumerate(hp):held.append(dict(id=n+'-test'+str(j),source=n,phase=phase,train=fp[0],test=p,answer=ans))
 return body,m,states,sources,fits,held

def validate(seed):
 body,m,states,sources,_,_=fixture(seed);a=QualifiedPacket.issue(m,key(NAMES[0]));h=a.packet.h().ravel();record(body,'obs-'+NAMES[1],NAMES[1],states[NAMES[1]]);m=m.refresh();a=QualifiedPacket.issue(m,key(NAMES[0]));b=QualifiedPacket.issue(m,key(NAMES[1]));u=a.packet.h().ravel();v=b.packet.h().ravel()
 assert np.array_equal(u>0,v>0) and not np.array_equal(u,v) and np.max(abs(u-h))<=2.1e-8
 assert np.max(abs(swap_values(u)-v))<1e-12
 return dict(seed=seed,positive=int((u>0).sum()),difference=float(np.linalg.norm(u-v)),sources=[a.packet.source_pin,b.packet.source_pin],field_sha=[a.packet.h_sha,b.packet.h_sha],same_support_sha=sha256((u>0).tobytes()).hexdigest())
