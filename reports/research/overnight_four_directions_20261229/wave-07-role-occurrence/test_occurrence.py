import copy
from pathlib import Path
from types import SimpleNamespace
import pytest
from probe import core
from occurrence import analyze,verify,reverse
from fixtures import CASES
@pytest.fixture(scope='module')
def cores():
 a=SimpleNamespace(assets=Path(__file__).resolve().parents[1]/'lane-web-r2-assets')
 return core(a,95,'forward'),core(a,95,'reverse')
def receipt(c,t):
 return analyze(c.role_filler_binder,t,c.encode_text(t),c._id_to_token_raw)
@pytest.mark.parametrize('i',range(len(CASES)))
def test_registration_order_independent_and_inverse(cores,i):
 t=CASES[i][1]
 a,b=[receipt(c,t) for c in cores]
 assert a==b
 assert reverse((' '+a['canonical']).encode(),a['edits'])==bytes.fromhex(a['source_hex'])
 assert verify(a,cores[0].role_filler_binder,t,cores[0].encode_text(t),cores[0]._id_to_token_raw)
def test_single_matches_stock(cores):
 c=cores[0];t='archive doctor status';r=receipt(c,t)
 assert r['bindings']==c.role_filler_binder.extract_slot_bindings(t)=={'person':'doctor'}
 assert r['canonical']=='archive person status'
def test_multiple_roles_not_arbitrarily_resolved(cores):
 t='doctor follows pilot'
 stock=[c.role_filler_binder.extract_slot_bindings(t) for c in cores]
 assert stock[0]!=stock[1]
 r=receipt(cores[0],t);assert r['bindings']=={} and len(r['spans'])==2 and r['canonical']==t
def test_repeated_filler_not_assumed_coreference(cores):
 r=receipt(cores[0],'doctor follows doctor');assert r['bindings']=={} and len(r['spans'])==2 and r['spans'][0]['start']!=r['spans'][1]['start']
def test_overlap_no_order_policy(cores):
 r=receipt(cores[0],'archive red valve status');assert r['bindings']=={} and 'overlapping_occurrences' in r['deferred']['device'] and 'overlapping_occurrences' in r['deferred']['component']
def test_canonical_present_does_not_invent(cores):
 r=receipt(cores[0],'person follows doctor');assert r['bindings']=={} and 'native_ineligible' in r['deferred']['person']
def test_exact_utf8_roundtrip_and_subtoken(cores):
 r=receipt(cores[0],'archive 猫 status')
 assert bytes.fromhex(r['spans'][0]['source_hex']).decode()=='猫'
 assert r['spans'][0]['pieces'] and r['source_hex']
def test_receipt_tampering(cores):
 c=cores[0];t='archive doctor status';r=receipt(c,t);r['spans'][0]['pieces'][0][1]+=1
 assert not verify(r,c.role_filler_binder,t,c.encode_text(t),c._id_to_token_raw)
def test_changed_source(cores):
 c=cores[0];r=receipt(c,'archive doctor status');t='archive pilot status'
 assert not verify(r,c.role_filler_binder,t,c.encode_text(t),c._id_to_token_raw)
def test_wrong_ids_rejected(cores):
 c=cores[0]
 with pytest.raises(ValueError):analyze(c.role_filler_binder,'archive doctor status',c.encode_text('archive pilot status'),c._id_to_token_raw)
def test_stale_map_rejected(cores):
 c=cores[0];t='archive doctor status';r=receipt(c,t);b=c.role_filler_binder
 old=b.dynamic_stdp_role_map['doctor']
 try:
  b.dynamic_stdp_role_map['doctor']='operator'
  assert not verify(r,b,t,c.encode_text(t),c._id_to_token_raw)
 finally:b.dynamic_stdp_role_map['doctor']=old
def test_tampered_canonical(cores):
 r=receipt(cores[0],'archive doctor status')
 with pytest.raises(ValueError):reverse(b' archive pilot status',r['edits'])
