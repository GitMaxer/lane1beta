import copy,unittest
import torch
from comparison_digest import comparison
class TestComparison(unittest.TestCase):
 def setUp(self):
  self.v={"core":{"language_memory_records":[{"observed_at":"2026-01-01T10:00:00+00:00","value":[1,2],"row":0},{"observed_at":"2026-01-01T10:00:01+00:00","value":[3,4],"row":1}],"other":"X"},"moe_cortex":{"w":torch.tensor([1.,2.])},"other":{"observed_at":"untouched"}}
 def test_timestamp_only(self):
  a=comparison(self.v);v=copy.deepcopy(self.v);v["core"]["language_memory_records"][0]["observed_at"]="2026-01-02T10:00:00+00:00";b=comparison(v)
  self.assertNotEqual(a["full_sha"],b["full_sha"]);self.assertNotEqual(a["timestamp_sha"],b["timestamp_sha"]);self.assertEqual(a["comparison_sha"],b["comparison_sha"]);self.assertEqual(a["omitted_path_sha"],b["omitted_path_sha"])
 def test_every_other_value_preserved(self):
  a=comparison(self.v)
  for change in (lambda v:v["core"]["language_memory_records"][0]["value"].append(3),lambda v:v["other"].update(observed_at="different"),lambda v:v["moe_cortex"]["w"].add_(1),lambda v:v["core"]["language_memory_records"].reverse(),lambda v:v["core"]["language_memory_records"].pop()):
   v=copy.deepcopy(self.v);change(v);self.assertNotEqual(a["comparison_sha"],comparison(v)["comparison_sha"])
 def test_fail_closed_missing_and_invalid(self):
  for change in (lambda v:v["core"]["language_memory_records"][0].pop("observed_at"),lambda v:v["core"]["language_memory_records"][0].update(observed_at="not time"),lambda v:v["core"]["language_memory_records"][0].update(observed_at="2026-01-01T10:00:00"),lambda v:v["core"]["language_memory_records"][0].update(observed_at="2026-01-01T10:00:00+01:00")):
   v=copy.deepcopy(self.v);change(v)
   with self.assertRaises(ValueError):comparison(v)
if __name__=="__main__":unittest.main()
