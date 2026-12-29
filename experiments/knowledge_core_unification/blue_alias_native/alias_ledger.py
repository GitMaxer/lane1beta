"""Immutable external alias observations, separate from exact literal receipt."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
def req(v,m):
 if not v:raise ValueError(m)
@dataclass(frozen=True)
class Ground:
 literal:str
 opaque:str
 group:str
 occurrence:str
class Ledger:
 def __init__(self,records):
  bank=defaultdict(lambda:defaultdict(set));ids={}
  for g in records:
   req(type(g)is Ground and all(type(x)is str and 0<len(x)<=128 for x in (g.literal,g.opaque,g.group,g.occurrence)),'valid external ground observation')
   req(g.occurrence not in ids or ids[g.occurrence]==g,'conflicting ground occurrence')
   ids[g.occurrence]=g;bank[g.literal][g.opaque].add(g.group)
  resolved={literal:next(iter(labels))for literal,labels in bank.items()if len(labels)==1 and len(next(iter(labels.values())))>=2}
  refs=defaultdict(list)
  for literal,label in resolved.items():refs[label].append(literal)
  self._resolved=MappingProxyType(resolved);self._refs=MappingProxyType({label:min(literals)for label,literals in refs.items()});self.records=tuple(ids.values())
 def resolve(self,literal):return self._resolved.get(literal)
 def reference(self,opaque):return self._refs.get(opaque)
 def key(self,r):
  label=self.resolve(r.identity)
  return None if label is None else (r.scope,r.role,r.source_class,label)
