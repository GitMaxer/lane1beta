"""One real source body, either stock raw or actual sole carrier; never both."""
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface
from experiments.knowledge_core_unification.purple_compact_sole_jan01.carrier import CodecPolicy
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import CompactGate
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from experiments.knowledge_core_unification.purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from sole_deep import SoleSurface
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,DESCTARGET,random_field,rec,packet,EMPTY,mutations
from experiments.knowledge_core_unification.hkb.contract import require
SIZES={79101:(256,3,2,16),79103:(512,4,3,24),79109:(512,5,4,32)}
MODES=('raw','flat','compact','persistent')
def build(seed,mode,shape=None):
 width,nc,nr,no=shape or SIZES[seed];rng=np.random.default_rng(seed);tag='public-'+str(seed);contexts=tuple(tag+f'-context-{j:02d}' for j in range(nc+1));objects=tuple(tag+f'-object-{j:03d}' for j in range(no+1));roles=PRED[:nr+1];targets=tuple(tag+f'-target-{i:03d}' for i in range(no+1));schema={p:ROLES[p] for p in roles}|{DESC[f]:DROLES for f in FACTORS};owner=KnowledgeBody(tag,list(contexts)+list(objects)+list(roles)+list(targets)+[DESCTARGET,tag+'-other-target'],schema,deep_limit=4096)
 axes=(contexts,roles,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)};markers['object'][objects[1]]=markers['object'][objects[0]];base_fields={o:random_field(rng) for o in objects};base_fields[objects[1]]=base_fields[objects[0]]
 reg=(tag,'registry',0);desc_records={};records={};fields={}
 for f,axis in zip(FACTORS,axes):
  for ident in axis[:-1]:
   eid='descriptor-'+ident;pins=rec(owner,tag,eid,ident,DESC[f],DESCTARGET,EMPTY,markers[f][ident],reg);desc_records[f,ident]=(eid,pins)
 chosen=(contexts[0],roles[0],objects[0]);distant=(contexts[-2],roles[-2],objects[-2]);missing=(contexts[0],roles[0],objects[1]);observed={chosen,distant}
 for c in contexts[:-1]:
  for p in roles[:-1]:
   for o in objects[:-1]:
    if (c,p,o)!=missing and rng.random()<.13:observed.add((c,p,o))
 for c,p,o in sorted(observed):
  t=targets[objects.index(o)];v=base_fields[o];eid='event-'+c+'-'+p+'-'+o;pins=rec(owner,tag,eid,o,p,t,EMPTY,v,(tag,c,0));records[c,p,o]=(eid,t,pins);fields[c,p,o]=v
 future={'combo':missing,'identity':(contexts[0],roles[0],objects[-1]),'role':(contexts[0],roles[-1],objects[2]),'context':(contexts[-1],roles[0],objects[3])}
 for k in future.values():fields[k]=base_fields[k[2]]
 require(mode in MODES,'unknown explicit carrier')
 if mode=='raw':body=BodyInterface(Memory.acquire(owner,tuple(schema),width=width,seed=seed),owner)
 else:
  policy=CodecPolicy(tuple(sorted(schema)),seed,representation='flat' if mode=='flat' else 'compact',locality='direct' if mode=='flat' else 'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19)
  if mode=='persistent':PersistentAtlas.attach(owner);gate=PersistentCompactGate(owner,policy,50_000_000)
  else:gate=CompactGate(owner,policy,50_000_000)
  body=SoleSurface(gate)
 return dict(seed=seed,width=width,mode=mode,tag=tag,axes=axes,markers=markers,fields=fields,records=records,desc_records=desc_records,body=body,missing=missing,future=future,targets=targets,base_fields=base_fields,distant=distant,chosen=chosen,revised_field=random_field(rng),rng=rng)
