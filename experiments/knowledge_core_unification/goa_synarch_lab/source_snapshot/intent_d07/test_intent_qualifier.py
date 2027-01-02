import unittest,json
from pathlib import Path
from intent_qualifier import *
from intent_lab import base,run,adversaries
class Tests(unittest.TestCase):
    def test_explicit_tag_control_all_manifest_tasks(self):
        manifest=json.loads((Path(__file__).parent.parent/"operator_lab/operator_manifest.json").read_text())
        self.assertEqual(set(BY_TASK),{x["task"]for x in manifest["operators"]})
        for s in SPECS:
            d=qualify(replace(base(s.family),tag=s.task));self.assertEqual((d.status,d.task),("qualified",s.task))
    def test_structural_unique_typed_path(self):
        d=qualify(replace(base("typed"),role_arity=3));self.assertEqual((d.status,d.task),("qualified","path"))
        d=qualify(base("typed"));self.assertEqual(d.status,"clarify");self.assertEqual(set(d.candidates),{"lookup","path"})
    def test_hypothesis_disambiguation(self):
        d=qualify(replace(base("group"),restriction="local_unknown_degree"));self.assertEqual(d.task,"plex2")
        d=qualify(replace(base("group"),output="hypothetical_group"));self.assertEqual(d.status,"clarify");self.assertEqual(d.field,"restriction")
    def test_available_chart_and_sensor_do_not_choose_purpose(self):
        d=qualify(base("candidate"));self.assertEqual(d.status,"clarify");self.assertEqual(set(d.candidates),{"rank","observe"})
    def test_minimal_question_per_alias_group(self):
        for f in ("typed","pattern","group","candidate"):
            d=qualify(base(f));self.assertEqual(d.status,"clarify")
            for t in d.candidates:self.assertEqual(qualify(provide(base(f),d,t)).task,t)
    def test_protected_explicit_missing_prerequisite(self):
        q=replace(base("pattern"),tag="selected",available=ALL_REQ-{"selected_inventory"})
        d=qualify(q);self.assertEqual(d.field,"available:selected_inventory");self.assertEqual(d.task,"selected")
        q2=provide(q,d,"selected");self.assertEqual(qualify(q2).task,"selected")
    def test_scope_and_malformed_refusal(self):
        self.assertEqual(len(adversaries()),11)
        self.assertEqual(qualify(replace(base("typed"),tag=[])).status,"refused")
        self.assertEqual(qualify(replace(base("typed"),output=[])).status,"refused")
    def test_fresh_mixes_and_alias_ambiguity(self):
        for seed in (2027010271,2027010272):
            rows=run(seed,seed==2027010272);self.assertEqual(len(rows),352)
            self.assertTrue(all(r["qualified"]["correct"]for r in rows))
            for r in rows:
                if r["panel"]=="alias":self.assertEqual(len(r["qualified"]["questions"]),1);self.assertEqual(len(r["explicit_tag"]["questions"]),0)
if __name__=="__main__":unittest.main()
