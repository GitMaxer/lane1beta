import pytest
from test_occurrence import cores,receipt
from optimized import matched_only
from compiled import CompiledOccurrenceIndex
from fixtures import CASES
def test_equality_all(cores):
 for c in cores:
  idx=CompiledOccurrenceIndex(c.role_filler_binder)
  for _,t in CASES:
   args=(c.role_filler_binder,t,c.encode_text(t),c._id_to_token_raw)
   assert receipt(c,t)==matched_only(*args)==idx.analyze(*args)
def test_stale_rejected(cores):
 c=cores[0];b=c.role_filler_binder;idx=CompiledOccurrenceIndex(b);t='archive doctor status'
 old=b.dynamic_stdp_role_map['doctor']
 try:
  b.dynamic_stdp_role_map['doctor']='operator'
  with pytest.raises(ValueError):idx.analyze(b,t,c.encode_text(t),c._id_to_token_raw)
 finally:b.dynamic_stdp_role_map['doctor']=old
def test_equal_map_different_order(cores):
 c,d=cores;idx=CompiledOccurrenceIndex(c.role_filler_binder);t='doctor follows pilot'
 assert idx.analyze(d.role_filler_binder,t,d.encode_text(t),d._id_to_token_raw)==receipt(d,t)
