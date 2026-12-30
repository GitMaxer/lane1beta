"""Detached typed-tree exporter/strict comparator tests; no actual Flat owner."""
import contextlib,gzip,json,tempfile,types,unittest
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from owner_diff_v12c import snapshot_fields
from run_native_v23_field_export import compile_driver,export_payload,field_observer
from audit_native_v23_field_export import compare_fields

class Tests(unittest.TestCase):
 def sample(self,stamp,extra=1):return dict(core=dict(language_memory_records=[dict(pair_id='pair0',observed_at=stamp,prompt='literal source',response='hidden teacher')],x=extra),spiking_language_loop=dict(w_projector=torch.arange(4,dtype=torch.float32).reshape(2,2)))
 def test_export_only_exact_raw_diff_timestamp_not_waived(self):
  a=self.sample('2026-12-30T06:10:00+00:00');b=self.sample('2026-12-30T06:11:00+00:00');
  with tempfile.TemporaryDirectory()as d:
   p=Path(d);x=export_payload(p/'old.gz',snapshot_fields(a,data_sha256));y=export_payload(p/'new.gz',snapshot_fields(b,data_sha256));out=compare_fields(p,x,y,p/'diff.gz');self.assertEqual(out['raw_difference_counts']['raw_leaf_or_shape_difference'],1);self.assertEqual(out['changed_leaf_final_tokens'],{'observed_at':1});self.assertFalse(out['raw_strict_parity']);self.assertFalse(out['raw_strict_parity_waived']);self.assertEqual(out['record_fields']['old'][0]['pair_id']['value'],'pair0');self.assertEqual(out['record_fields']['kernel_v23'][0]['observed_at']['value'],'2026-12-30T06:11:00+00:00');self.assertGreater(len(gzip.decompress((p/'diff.gz').read_bytes())),0)
   self.assertEqual(out['old']['raw_owner'],data_sha256(a));self.assertEqual(out['kernel_v23']['raw_owner'],data_sha256(b))
   with self.assertRaises(FileExistsError):export_payload(p/'old.gz',snapshot_fields(a,data_sha256))
 def test_other_actual_leaf_retained_and_bad_hash_refused(self):
  a=self.sample('2026-12-30T06:10:00+00:00');b=self.sample('2026-12-30T06:11:00+00:00',extra=2)
  with tempfile.TemporaryDirectory()as d:
   p=Path(d);x=export_payload(p/'old.gz',snapshot_fields(a,data_sha256));y=export_payload(p/'new.gz',snapshot_fields(b,data_sha256));r=compare_fields(p,x,y,p/'diff.gz');self.assertEqual(r['raw_difference_counts']['raw_leaf_or_shape_difference'],2);self.assertEqual(r['changed_leaf_final_tokens'],{'observed_at':1,'x':1});self.assertFalse(r['raw_strict_parity_waived'])
   bad=dict(y,gzip_sha='0'*64)
   with self.assertRaises(RuntimeError):compare_fields(p,x,bad,p/'bad-diff.gz')
 def test_compile_exact_original_driver(self):
  run,pin=compile_driver();self.assertEqual(run.__globals__['MODES'],('source_cue',));self.assertTrue(pin['strict_comparator_unchanged']);self.assertTrue(pin['source_schedule_unchanged']);self.assertFalse(pin['model_changes']);self.assertFalse(pin['raw_strict_parity_waived'])
 def test_detached_export_observer_before_after_owner_rng(self):
  s=self.sample('2026-12-30T06:12:00+00:00');c=types.SimpleNamespace(chemistry=types.SimpleNamespace(tick=80),spiking_language_loop=types.SimpleNamespace(w_projector=s['spiking_language_loop']['w_projector']),export_runtime_state=lambda **kw:s);nr=types.SimpleNamespace(data_sha256=data_sha256,digest=lambda x:data_sha256(x.export_runtime_state(reuse_tensors=True,versions={})));rt=types.SimpleNamespace(nr=nr,torch=torch,g11=types.SimpleNamespace(rn=types.SimpleNamespace(ar=types.SimpleNamespace(available=lambda:4*1024**2))));scope=types.SimpleNamespace(gate=types.SimpleNamespace(row_digest=lambda:'same-row'),charts={});r=[]
  with tempfile.TemporaryDirectory()as d:
   field_observer(rt,c,scope,'source_cue','old',Path(d),r.append,lambda:None);self.assertEqual(r[0]['stamp_before'],r[0]['stamp_after']);self.assertTrue(r[0]['read_only_exact']);self.assertEqual(r[0]['field_index']['raw_owner'],data_sha256(s));self.assertFalse(r[0]['raw_strict_parity_waived']);self.assertTrue((Path(d)/r[0]['field_index']['file']).is_file())
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
