"""Read-only cached lexical matcher, fail closed on changed registration."""
import re
from occurrence import analyze
from ziwago.cognition.memory.role_filler import _literal_span_pattern
class CompiledOccurrenceIndex:
 def __init__(self,binder):
  self.mapping=dict(binder.dynamic_stdp_role_map)
  if any(not f or not r for f,r in self.mapping.items()):raise ValueError("invalid learned label")
  self.patterns=[(re.compile(_literal_span_pattern(f),flags=re.I),f,r) for f,r in sorted(self.mapping.items())]
 def analyze(self,binder,text,ids,vocab):
  if self.mapping!=binder.dynamic_stdp_role_map:raise ValueError("stale role index")
  subset={f:r for pattern,f,r in self.patterns if pattern.search(text)}
  clone=type(binder)();clone.dynamic_stdp_role_map=subset
  return analyze(clone,text,ids,vocab)
