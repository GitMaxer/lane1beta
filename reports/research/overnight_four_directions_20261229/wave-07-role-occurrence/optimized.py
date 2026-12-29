"""Equivalent matched-only native eligibility; still scans the registered map."""
import re
from occurrence import analyze
from ziwago.cognition.memory.role_filler import _literal_span_pattern
def matched_only(binder,text,ids,vocab):
 subset={}
 for filler,role in binder.dynamic_stdp_role_map.items():
  if not filler or not role:raise ValueError("invalid learned label")
  if re.search(_literal_span_pattern(filler),text,flags=re.I):subset[filler]=role
 clone=type(binder)();clone.dynamic_stdp_role_map=subset
 return analyze(clone,text,ids,vocab)
