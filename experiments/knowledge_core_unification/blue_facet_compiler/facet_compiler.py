"""Conservative learned typed query chart, wraps existing exact role compiler."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,importlib.util,sys
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]/'input_compiler'/'compiler.py'
SHA='2dc43c0c702dcf72232a6f1b808268be73f9bbf493ebd72444ee5942f172fdc5'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SHA:raise RuntimeError('exact base compiler')
sp=importlib.util.spec_from_file_location('blue_original_role_compiler',SOURCE);base=importlib.util.module_from_spec(sp);sys.modules[sp.name]=base;sp.loader.exec_module(base)
@dataclass(frozen=True)
class TypedObservation:
 observation:object
 facet:str
class FacetCompiler:
 def __init__(self,records):
  self.records=tuple(records);self.role=base.Compiler([x.observation for x in self.records]);self.query=defaultdict(lambda:defaultdict(set));self.facet_evidence={}
  for x in self.records:
   o=x.observation
   base.req(type(x.facet)is str and 0<len(x.facet)<=128,'typed observed query label')
   _,_,q=base.specimen(o);label=(o.requested_role,x.facet);self.query[q][label].add((o.group,o.source_id))
   ev=dict(group=o.group,source_id=o.source_id,raw_sha256=base.sha(o.raw),query_sha256=base.sha(q),annotation_sha256=base.sha(repr(label).encode()))
   base.req(o.source_id not in self.facet_evidence or self.facet_evidence[o.source_id]==ev,'differing facet annotation on same source id')
   self.facet_evidence[o.source_id]=ev
 def compile(self,raw,mode='compose'):
  c=self.role.compile(raw,mode)
  if c['status']!='candidate':return dict(c,authority=False)
  choices=self.role.candidates(raw)
  if len(choices)!=1:return dict(status='conflict',reason='source_chart_ambiguity',authority=False)
  _,q,_,_=choices[0];f=base.qualified(self.query,q)
  if f is None:return dict(status='conflict',reason='unqualified_or_conflicting_query_facet',authority=False)
  (role,facet),ev=f
  if role!=c['requested_role']:return dict(status='conflict',reason='role_facet_disagreement',authority=False)
  return dict(c,facet=facet,query_sha256=base.sha(q),facet_evidence=tuple(self.facet_evidence[i]for i in ev),authority=False)
 def bind(self,bpe,sid,rev,raw,ids,candidate):
  # Recompute qualification against current immutable observation bank; caller
  # cannot inject a facet label into an otherwise correct BPE receipt.
  correct=self.compile(raw)
  base.req(correct==candidate and correct['status']=='candidate','candidate facet provenance mismatch')
  b=bpe.bind(sid,rev,raw,ids,correct)
  return dict(b,schema='typed-role-input-candidate-v1',facet=correct['facet'],facet_evidence=list(correct['facet_evidence']),query_sha256=correct['query_sha256'],authority=False,execution_permitted=False)
