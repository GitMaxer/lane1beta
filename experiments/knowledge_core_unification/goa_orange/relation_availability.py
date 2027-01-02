"""Atomic exact numerical availability migration and adaptive storage.

No per-witness coordinate reconstructed from a class/pair aggregate.
All removed/migrated actor endpoints require explicit exact old records.
"""
from dataclasses import dataclass,field
from itertools import combinations
import numpy as np
from .factorized_relation_atlas import (Inventory,ObservedEndpoint,HybridMaskedAtlas,ExemplarAtlas,RelationCandidate,
    _binding,_exp,_integer,_mean,_int_bytes,_packed_class_bytes)

def _inventory_from_evidence(model,evidence,d,min_groups):
    if not evidence:raise ValueError('empty numerical inventory')
    model.evidence=dict(evidence);model.actors=tuple(sorted({u for u,c in evidence}));model.contexts=tuple(sorted({c for u,c in evidence}));model.d=d;model.min_groups=min_groups
    model.actor_index={u:i for i,u in enumerate(model.actors)};model.context_index={c:i for i,c in enumerate(model.contexts)};model.actor_mask_bytes=(len(model.actors)+7)//8;model.context_mask_bytes=(len(model.contexts)+7)//8
    model.actor_context_masks={u:0 for u in model.actors};model.context_actor_masks={c:0 for c in model.contexts}
    for u,c in evidence:model.actor_context_masks[u]|=1<<model.context_index[c];model.context_actor_masks[c]|=1<<model.actor_index[u]

def _verified_records(records,evidence,d,*,allow_new=False):
    by={}
    for v in records:
        if type(v)is not ObservedEndpoint or len(v.coordinate)!=d or v.binding_sha!=_binding(v)or (v.actor,v.context)in by:raise ValueError('explicit distinct exact endpoint operands')
        k=v.actor,v.context
        if not allow_new and evidence.get(k)!=(v.source_sha,v.target_sha,v.binding_sha):raise ValueError('historical operand binding mismatch')
        by[k]=v
    return by

def _migrate_inventory(model,old_records,new_records):
    old=_verified_records(old_records,model.evidence,model.d);new=_verified_records(new_records,{},model.d,allow_new=True)
    actors={u for u,c in (*old,*new)}
    if not actors:raise ValueError('explicit affected actor inventory')
    expected={k for k in model.evidence if k[0]in actors}
    if set(old)!=expected:raise ValueError('complete historical actor endpoint inventory required')
    ev={k:v for k,v in model.evidence.items()if k[0]not in actors};ev.update({k:(v.source_sha,v.target_sha,v.binding_sha)for k,v in new.items()})
    if not ev:raise ValueError('empty migrated inventory')
    e=tuple(max(q,*(_exp(v.coordinate[j])for v in new.values()))if new else q for j,q in enumerate(model.exponents))
    return old,new,actors,ev,e

def _as_record(model,key,coordinate):
    u,c=key;source,target,binding=model.evidence[key];v=ObservedEndpoint(u,c,source,target,tuple(coordinate))
    if v.binding_sha!=binding:raise ValueError('stored exemplar binding mismatch')
    return v

def retained_exemplars(model):
    """Only materialized individual records; never invert an aggregate."""
    if type(model)is HybridMaskedAtlas:return tuple(_as_record(model,k,v)for k,v in sorted(model.raw.items()))
    if type(model)is ExemplarAtlas:return tuple(_as_record(model,k,v)for k,v in sorted(model.values.items()))
    return ()

@dataclass(frozen=True)
class MigrationStats:
    affected_actors:int
    removed_endpoints:int
    added_endpoints:int
    changed_classes:int
    actors_added:int
    actors_removed:int
    contexts_added:int
    contexts_removed:int
    rescaled_coordinates:int
    rescaled_sum_slots:int
    raw_to_sum:int=0
    sum_to_raw:int=0
    changed_pair_slots:int=0
    execution_permitted:bool=field(default=False,init=False)

def _stats(model,out,old,new,actors,classes,e,rescaled_slots,raw_to_sum=0,sum_to_raw=0,changed_pair_slots=0):
    return MigrationStats(len(actors),len(old),len(new),classes,len(set(out.actors)-set(model.actors)),len(set(model.actors)-set(out.actors)),len(set(out.contexts)-set(model.contexts)),len(set(model.contexts)-set(out.contexts)),sum(a!=b for a,b in zip(model.exponents,e,strict=True)),rescaled_slots,raw_to_sum,sum_to_raw,changed_pair_slots)

def migrate_hybrid(model,old_records,new_records,*,known_records=()):
    if type(model)is not HybridMaskedAtlas:raise ValueError('exact hybrid snapshot required')
    old,new,actors,ev,e=_migrate_inventory(model,old_records,new_records);d=model.d;classes={};changed=set();rescale=any(a!=b for a,b in zip(model.exponents,e,strict=True));raw_to_sum=sum_to_raw=0
    # Context name masks remain stable during reindexing; numeric bit masks
    # reconstructed only from exact endpoint inventory after migration.
    for mask,member in model.classes.items():
        key=tuple(c for i,c in enumerate(model.contexts)if (mask>>i)&1);members=set(model.actors_for(member));kind=model.class_kind[mask]
        sums={c:[v<<(e[j]-model.exponents[j])for j,v in enumerate(model.sums[mask,c])]for c in key}if kind=='sum'else {}
        raw={(u,c):model.raw[u,c]for u in members for c in key}if kind=='raw'else {}
        classes[key]=[members,kind,sums,raw]
    for u in sorted(actors):
        oldctx=tuple(sorted(c for a,c in old if a==u))
        if not oldctx:continue
        row=classes[oldctx];members,kind,sums,raw=row
        if u not in members:raise ArithmeticError('old class membership')
        for c in oldctx:
            v=old[u,c]
            if kind=='sum':
                for j,q in enumerate(v.coordinate):sums[c][j]-=_integer(q,e[j])
            else:
                if np.asarray(raw[u,c],dtype='<f8').tobytes()!=np.asarray(v.coordinate,dtype='<f8').tobytes():raise ValueError('old raw operand mismatch')
                del raw[u,c]
        members.remove(u);changed.add(oldctx)
        if not members:del classes[oldctx]
    for u in sorted(actors):
        newctx=tuple(sorted(c for a,c in new if a==u))
        if not newctx:continue
        if newctx not in classes:classes[newctx]=[set(),'raw',{},{}]
        members,kind,sums,raw=classes[newctx]
        if u in members:raise ArithmeticError('duplicate migrated actor')
        members.add(u);changed.add(newctx)
        for c in newctx:
            v=new[u,c]
            if kind=='sum':
                for j,q in enumerate(v.coordinate):sums[c][j]+=_integer(q,e[j])
            else:raw[u,c]=v.coordinate
    # Known exact individual records only used if their new binding matches.
    supplied=_verified_records(known_records,ev,d)
    supplied.update(new)
    for key in sorted(changed):
        if key not in classes:continue
        members,kind,sums,raw=classes[key];rb=len(members)*len(key)*d*8
        if kind=='raw':
            z={c:[sum(_integer(raw[u,c][j],e[j])for u in members)for j in range(d)]for c in key}
            if _packed_class_bytes(tuple(z.values()),d)<=rb:
                classes[key]=[members,'sum',z,{}];raw_to_sum+=1
        else:
            if rb<_packed_class_bytes(tuple(sums.values()),d)and all((u,c)in supplied for u in members for c in key):
                rr={(u,c):supplied[u,c].coordinate for u in members for c in key}
                z={c:[sum(_integer(rr[u,c][j],e[j])for u in members)for j in range(d)]for c in key}
                if z!=sums:raise ValueError('explicit class operands do not match exact sums')
                classes[key]=[members,'raw',{},rr];sum_to_raw+=1
    out=object.__new__(HybridMaskedAtlas);_inventory_from_evidence(out,ev,d,model.min_groups);out.exponents=e;out.classes={};out.class_kind={};out.sums={};out.raw={}
    for key,(members,kind,sums,raw) in classes.items():
        mask=sum(1<<out.context_index[c]for c in key);am=sum(1<<out.actor_index[u]for u in members);out.classes[mask]=am;out.class_kind[mask]=kind
        if kind=='sum':out.sums.update({(mask,c):z for c,z in sums.items()})
        else:out.raw.update(raw)
    expected={}
    for u,k in out.actor_context_masks.items():expected[k]=expected.get(k,0)|(1<<out.actor_index[u])
    if expected!=out.classes:raise ArithmeticError('migrated class coverage mismatch')
    return out,_stats(model,out,old,new,actors,len(changed),e,len(model.sums)if rescale else 0,raw_to_sum,sum_to_raw)

class MutableDenseRelationAtlas(Inventory):
    """All positive shared intersections, including below threshold. Exact
    pair numerators permit availability update across threshold boundaries."""
    def __init__(self,records,min_groups=1):
        records=tuple(records);super().__init__(records,min_groups);self.exponents=tuple(max(_exp(v.coordinate[j])for v in records)for j in range(self.d));self.table={}
        values={(v.actor,v.context):v.coordinate for v in records}
        for a,b in combinations(self.contexts,2):
            mask=self.context_actor_masks[a]&self.context_actor_masks[b]
            if not mask:continue
            z=[0]*self.d
            for u in self.actors_for(mask):
                for j,(x,y)in enumerate(zip(values[u,a],values[u,b],strict=True)):z[j]+=_integer(y,self.exponents[j])-_integer(x,self.exponents[j])
            self.table[a,b]=(z,mask)
    @property
    def widths(self):return tuple(max((_int_bytes(z[j])for z,m in self.table.values()),default=1)for j in range(self.d))
    @property
    def model_bytes(self):return 4*self.d+len(self.table)*(sum(self.widths)+self.actor_mask_bytes+4)
    def query(self,a,b,*,with_evidence=True):
        a,b,sign=self._checked_pair(a,b);z=self.table.get((a,b));mask=self.context_actor_masks[a]&self.context_actor_masks[b]
        if z is None or mask.bit_count()<self.min_groups:return RelationCandidate('insufficient_shared_actors',actors=self.actors_for(mask))
        v,m=z
        if m!=mask:raise ArithmeticError('dense shared inventory')
        out=_mean(v,mask.bit_count(),self.exponents)
        if sign<0:out=tuple(-x for x in out);a,b=b,a
        return self.receipt(a,b,mask,out,with_evidence=with_evidence)
    def revise_value(self,old,new):
        _verified_records((old,),self.evidence,self.d);_verified_records((new,),{},self.d,allow_new=True)
        if (old.actor,old.context)!=(new.actor,new.context):raise ValueError('value-only revision')
        e=tuple(max(q,_exp(v))for q,v in zip(self.exponents,new.coordinate,strict=True));rescale=sum(a!=b for a,b in zip(self.exponents,e,strict=True))
        if rescale:
            for z,m in self.table.values():
                for j,(a,b)in enumerate(zip(self.exponents,e,strict=True)):z[j]<<=b-a
        self.exponents=e;delta=[_integer(y,q)-_integer(x,q)for x,y,q in zip(old.coordinate,new.coordinate,e,strict=True)];bit=1<<self.actor_index[old.actor];slots=0
        for (a,b),(z,m)in self.table.items():
            if old.context not in (a,b)or not m&bit:continue
            sign=1 if old.context==b else -1
            for j in range(self.d):z[j]+=sign*delta[j]
            slots+=1
        self.evidence[old.actor,old.context]=(new.source_sha,new.target_sha,new.binding_sha)
        return dict(changed_context=old.context,changed_sum_slots=slots,changed_raw_slots=0,rescaled_coordinates=rescale,rescaled_sum_slots=len(self.table)if rescale else 0)

def dense_from_hybrid(model):
    if type(model)is not HybridMaskedAtlas:raise ValueError('exact hybrid snapshot required')
    out=object.__new__(MutableDenseRelationAtlas);_inventory_from_evidence(out,model.evidence,model.d,model.min_groups);out.exponents=model.exponents;out.table={}
    for a,b in combinations(model.contexts,2):
        bits=(1<<model.context_index[a])|(1<<model.context_index[b]);mask=0;z=[0]*model.d
        for k,m in model.classes.items():
            if k&bits!=bits:continue
            mask|=m
            if model.class_kind[k]=='sum':
                A=model.sums[k,a];B=model.sums[k,b]
                for j in range(model.d):z[j]+=B[j]-A[j]
            else:
                for u in model.actors_for(m):
                    for j,(x,y)in enumerate(zip(model.raw[u,a],model.raw[u,b],strict=True)):z[j]+=_integer(y,model.exponents[j])-_integer(x,model.exponents[j])
        if mask:out.table[a,b]=(z,mask)
    return out

def migrate_dense(model,old_records,new_records):
    if type(model)is not MutableDenseRelationAtlas:raise ValueError('exact mutable dense snapshot required')
    old,new,actors,ev,e=_migrate_inventory(model,old_records,new_records);d=model.d;rescale=any(a!=b for a,b in zip(model.exponents,e,strict=True));changed=set()
    table={k:([v<<(e[j]-model.exponents[j])for j,v in enumerate(z)],set(model.actors_for(m)))for k,(z,m)in model.table.items()}
    for u in sorted(actors):
        cs=sorted(c for a,c in old if a==u)
        for a,b in combinations(cs,2):
            z,groups=table[a,b]
            if u not in groups:raise ArithmeticError('old pair membership')
            for j,(x,y)in enumerate(zip(old[u,a].coordinate,old[u,b].coordinate,strict=True)):z[j]-=_integer(y,e[j])-_integer(x,e[j])
            groups.remove(u);changed.add((a,b))
            if not groups:del table[a,b]
        cs=sorted(c for a,c in new if a==u)
        for a,b in combinations(cs,2):
            z,groups=table.setdefault((a,b),([0]*d,set()))
            for j,(x,y)in enumerate(zip(new[u,a].coordinate,new[u,b].coordinate,strict=True)):z[j]+=_integer(y,e[j])-_integer(x,e[j])
            groups.add(u);changed.add((a,b))
    out=object.__new__(MutableDenseRelationAtlas);_inventory_from_evidence(out,ev,d,model.min_groups);out.exponents=e;out.table={}
    for k,(z,groups)in table.items():out.table[k]=(z,sum(1<<out.actor_index[u]for u in groups))
    expected={(a,b):out.context_actor_masks[a]&out.context_actor_masks[b]for a,b in combinations(out.contexts,2)if out.context_actor_masks[a]&out.context_actor_masks[b]}
    if {k:m for k,(z,m)in out.table.items()}!=expected:raise ArithmeticError('migrated dense pair coverage')
    return out,_stats(model,out,old,new,actors,0,e,len(model.table)if rescale else 0,changed_pair_slots=len(changed))

def migrate_exemplar(model,old_records,new_records):
    if type(model)is not ExemplarAtlas:raise ValueError('exact exemplar snapshot required')
    old,new,actors,ev,e=_migrate_inventory(model,old_records,new_records)
    records=[v for v in retained_exemplars(model)if v.actor not in actors]+list(new.values());out=ExemplarAtlas(records,model.min_groups)
    # Exact raw values permit fresh dyadic exponent choice; pair outputs
    # remain correctly rounded, even if exact common denominator narrows.
    return out,_stats(model,out,old,new,actors,0,e,0)

def migrate_numeric(model,old_records,new_records,*,known_records=()):
    if type(model)is HybridMaskedAtlas:return migrate_hybrid(model,old_records,new_records,known_records=known_records)
    if type(model)is MutableDenseRelationAtlas:return migrate_dense(model,old_records,new_records)
    if type(model)is ExemplarAtlas:return migrate_exemplar(model,old_records,new_records)
    raise ValueError('mutable numerical representation required')

@dataclass(frozen=True)
class AdaptiveMigrationStorage:
    model:object
    kind:str
    candidates:tuple
    unavailable:tuple
    execution_permitted:bool=field(default=False,init=False)

def choose_migration_storage(model,*,known_records=()):
    """Memory-only exact mutable choice. No aggregate→individual inversion."""
    supplied=_verified_records(known_records,model.evidence,model.d);supplied.update({(v.actor,v.context):v for v in retained_exemplars(model)});complete=set(supplied)==set(model.evidence)
    candidates={};unavailable=[]
    if type(model)is HybridMaskedAtlas:
        candidates['hybrid']=model;candidates['dense']=dense_from_hybrid(model)
    elif type(model)is MutableDenseRelationAtlas:candidates['dense']=model
    elif type(model)is ExemplarAtlas:candidates['exemplar']=model
    else:raise ValueError('mutable numerical storage')
    if complete:
        records=tuple(supplied[k]for k in sorted(supplied))
        if 'hybrid'not in candidates:candidates['hybrid']=HybridMaskedAtlas(records,model.min_groups)
        if 'dense'not in candidates:candidates['dense']=dense_from_hybrid(candidates['hybrid'])
        if 'exemplar'not in candidates:candidates['exemplar']=ExemplarAtlas(records,model.min_groups)
    else:
        for k in ('hybrid','exemplar'):
            if k not in candidates:unavailable.append(k)
    # Stable dense tie preference for cheap direct query.
    ordered=tuple((k,candidates[k].model_bytes)for k in ('dense','hybrid','exemplar')if k in candidates);kind=min(ordered,key=lambda z:z[1])[0]
    return AdaptiveMigrationStorage(candidates[kind],kind,ordered,tuple(unavailable))
