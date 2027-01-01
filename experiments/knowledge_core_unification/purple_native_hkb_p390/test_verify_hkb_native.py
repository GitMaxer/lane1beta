"""Mutation tests for the sealed native evidence envelope."""
import unittest,json
from pathlib import Path
from .verify_hkb_native import verify,ReceiptError
E=Path(__file__).parent/'evidence'/'hkb-native-12047.json'
def fixture():return json.loads(E.read_text())
def cue(x):return next(r for r in x['results'] if r['arm']=='hd256' and r['cue_applied'])
class TestReceipt(unittest.TestCase):
 def test_original(self):
  r=verify(fixture());self.assertEqual((r['rows'],r['scores'],r['physical_ticks']), (210,417,837))
  self.assertEqual(r['negative_rows'],r['negative_native_outputs'])
 def reject(self,fn):
  x=fixture();fn(x)
  with self.assertRaises((ReceiptError,AssertionError)):verify(x)
 def test_ledger(self):self.reject(lambda x:x.__setitem__('physical_ticks',836))
 def test_vocabulary(self):self.reject(lambda x:cue(x)['score_trace'][0].__setitem__('count',2))
 def test_stale_generation(self):self.reject(lambda x:cue(x)['source_receipt'].__setitem__('generation','0'*64))
 def test_wrong_address_proof(self):
  def bad(x):
   r=cue(x);m=next(m for m in x['memory_states'] if m['phase']=='acquire' and m['width']==256)
   other=next(p for page in m['pages'] for p in page['proofs'] if p!=r['source_receipt']['proof'])
   r['source_receipt']['proof']=other;r['applications'][0]['source_proof']=other
  self.reject(bad)
 def test_provenance(self):self.reject(lambda x:cue(x)['applications'][0].__setitem__('source_request_sha','0'*64))
 def test_dose(self):self.reject(lambda x:next(r for r in x['results']if r['arm']=='sham' and r['cue_applied']).__setitem__('physical_ticks',5))
 def test_old_regression(self):self.reject(lambda x:next(r for r in x['results']if r['group']=='old' and r['phase']=='revise').__setitem__('eos',False))
 def test_negative_authority(self):
  def bad(x):
   r=next(r for r in x['results']if r['arm']=='hd256' and r['target'] is None)
   r['source_receipt']['value']='high'
  self.reject(bad)
 def test_no_global_mutation(self):self.reject(lambda x:x.__setitem__('global_matrix_exact',False))
 def test_explicit_unmatched_dose_receipt_scope(self):
  x=fixture();r=next(r for r in x['results']if r['arm']=='sham' and r['cue_applied'])
  r['physical_ticks']+=1;x['physical_ticks']+=1
  with self.assertRaises(ReceiptError):verify(x)
  v=verify(x,strict_equal_dose=False)
  self.assertFalse(v['all_sham_doses_matched']);self.assertTrue(v['scientific_equal_dose_subset_only'])
  self.assertEqual(v['controls']['sham_equal_response_ticks'],v['controls']['sham_rows']-1)
