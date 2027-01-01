import json,unittest
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
class Diagnostic(unittest.TestCase):
 def test_actual_diagnostic_ndarray_pack_receipt(self):
  # The legacy error paths receive `d=ds[zone][slot]`, ndarray FP32.
  d=np.linspace(0,1,64,dtype=np.float32)[::-1]
  # Copy before conversion preserves raw contiguous bytes and supports negative strides.
  self.assertEqual(packed(torch.from_numpy(np.ascontiguousarray(d).copy())),packed(torch.tensor(d.copy())))
  with self.assertRaises(AttributeError):packed(d)
  r=json.loads((Path(__file__).parent/'diagnostic_receipt.json').read_text());self.assertEqual(r['status'],'actual_dose_refused');self.assertEqual(r['receipt_status'],'joint_refused_before_slot_delivery');self.assertNotEqual(r['expected_base_sha'],r['actual_base_sha']);self.assertEqual(r['planned_delta']['dtype'],'<f4');self.assertEqual(r['planned_delta']['shape'],[64]);self.assertEqual(r['committed_before_refusal'],6)
