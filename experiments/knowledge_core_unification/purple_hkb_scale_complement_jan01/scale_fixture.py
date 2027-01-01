"""Large latent Cartesian factor universe, actual sparse source facts only."""
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import require
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,DESCTARGET,random_field,rec,packet,EMPTY,mutations as prior_mutations
SCALES={78301:(256,16,4,192,96),78303:(512,32,4,384,192),78309:(512,48,4,640,320)}
NOTE='source-note28';NROLES=('note-from','note-to')
def build_scale(seed,shape=None):
 width,nc,nr,no,nobs=shape or SCALES[seed];rng=np.random.default_rng(seed);tag='scale-'+str(seed);contexts=tuple(tag+f'-context-{j:03d}' for j in range(nc+1));objects=tuple(tag+f'-object-{j:04d}' for j in range(no+1));roles=PRED[:nr+1];targets=tuple(tag+f'-target-{i:04d}' for i in range(no+1));schema={p:ROLES[p] for p in roles}|{DESC[f]:DROLES for f in FACTORS}|{NOTE:NROLES}
 owner=KnowledgeBody(tag,list(contexts)+list(objects)+list(roles)+list(targets)+[DESCTARGET,tag+'-other-target'],schema,deep_limit=4096)
 axes=(contexts,roles,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)};markers['object'][objects[1]]=markers['object'][objects[0]];base_fields={o:random_field(rng) for o in objects};base_fields[objects[1]]=base_fields[objects[0]]
 reg=(tag,'registry',0);desc_records={};records={};fields={}
 for f,axis in zip(FACTORS,axes):
  for ident in axis[:-1]:
   eid='descriptor-'+ident;pins=rec(owner,tag,eid,ident,DESC[f],DESCTARGET,EMPTY,markers[f][ident],reg);desc_records[f,ident]=(eid,pins)
 chosen=(contexts[0],roles[0],objects[0]);distant=(contexts[-2],roles[-2],objects[-2]);missing=(contexts[0],roles[0],objects[1]);observed={chosen,distant}
 # Sample observed sparse actual tuples without creating/materializing product codebook.
 while len(observed)<nobs:
  i=int(rng.integers(nc*nr*no))
  ci,ri,oi=np.unravel_index(int(i),(nc,nr,no));k=(contexts[ci],roles[ri],objects[oi])
  if k!=missing:observed.add(k)
  if len(observed)>=nobs:break
 require(len(observed)==nobs and missing not in observed,'actual sparse source fixture mismatch')
 for c,p,o in sorted(observed):
  t=targets[objects.index(o)];v=base_fields[o];eid='event-'+c+'-'+p+'-'+o;pins=rec(owner,tag,eid,o,p,t,EMPTY,v,(tag,c,0));records[c,p,o]=(eid,t,pins);fields[c,p,o]=v
 future={'combo':missing,'identity':(contexts[0],roles[0],objects[-1]),'role':(contexts[0],roles[-1],objects[2]),'context':(contexts[-1],roles[0],objects[3])}
 for k in future.values():fields[k]=base_fields[k[2]]
 # Note predicate explicitly excluded from numeric stock memory, source authority remains real.
 body=BodyInterface(Memory.acquire(owner,tuple(p for p in schema if p!=NOTE),width=width,seed=seed),owner)
 return dict(seed=seed,width=width,tag=tag,axes=axes,markers=markers,fields=fields,records=records,desc_records=desc_records,body=body,missing=missing,future=future,targets=targets,base_fields=base_fields,distant=distant,chosen=chosen,revised_field=random_field(rng),rng=rng)
def mutations(w):
 for name,ops in prior_mutations(w):
  yield name,ops
  if name=='new_context':
   # Real source-only edit/revoke (predicate excluded from M), then later actual same CAS ABA.
   o=w['axes'][2][0];target=w['targets'][0];scope=(w['tag'],'notes',0);f=w['base_fields'][o];eid='source-only-note28'
   yield 'source_only_note',tuple(Write(packet(eid,f'note-witness-{g}',o,NOTE,target,EMPTY,f,scope),None) for g in (0,1))
   pins=tuple(_receipt(pin) for pin,row in w['body'].owner._active.values() if row.event==eid)
   require(len(pins)==2,'source-only note receipts missing')
   yield 'source_only_revoke',tuple(Revoke(p) for p in pins)
PHASES=('initial','new_combo','new_identity','new_role','new_context','source_only_note','source_only_revoke','local_revision','weak_competitor','revoke_competitor','revoke_combo','same_cas_aba')
FULL=('initial','same_cas_aba')
FOCUS={
 'new_combo':('distant','missing_combo','missing_mix','old','new_identity','unknown'),
 'new_identity':('distant','missing_mix','new_identity','new_role','old','partial_distant'),
 'new_role':('distant','missing_mix','new_role','new_context','old','unknown'),
 'new_context':('distant','missing_mix','new_context','new_identity','new_role','mixed_existing'),
 'source_only_note':('distant','missing_mix','old','new_context','alias_no_bound','unknown'),
 'source_only_revoke':('distant','missing_mix','old','new_context','alias_no_bound','unknown'),
 'local_revision':('distant','old','old_revised','missing_mix','new_context','mixed_existing'),
 'weak_competitor':('distant','old','old_revised','missing_mix','mixed_existing','unknown'),
 'revoke_competitor':('distant','old','old_revised','missing_mix','mixed_existing','partial_distant'),
 'revoke_combo':('distant','old_revised','missing_combo','missing_mix','new_context','unknown'),
}
