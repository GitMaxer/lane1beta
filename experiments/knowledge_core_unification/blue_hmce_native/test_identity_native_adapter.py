import dataclasses,math,unittest
import numpy as np
import identity_source_panel as s
import identity_native_adapter as a
from native_adapter import transport
from typed_geometry import vector_sha

class Identity(unittest.TestCase):
    def test_literal_collision_and_opaque_role_swap(self):
        atlas,_=a.make_atlas("A")
        rows=s.sources("A")
        x,y=rows[0],rows[4] # same two homonyms, role-swapped tag, same question
        u,g=a.direction(atlas,x,"literal");v,h=a.direction(atlas,y,"literal")
        self.assertTrue(np.array_equal(u,v))
        w,i=a.direction(atlas,x,"opaque");z,j=a.direction(atlas,y,"opaque")
        self.assertGreater(float(np.linalg.norm(w-z)),.1)
        self.assertEqual(i["explicit_source_authority"][0]["literal"],i["explicit_source_authority"][1]["literal"])
        self.assertNotEqual(i["explicit_source_authority"][0]["anchor_digest"],i["explicit_source_authority"][1]["anchor_digest"])
        self.assertTrue(all(x["residual_equal"]for x in i["explicit_source_authority"]))
        self.assertEqual(i["explicit_source_authority"][0]["anchor_digest"],j["explicit_source_authority"][1]["anchor_digest"])
    def test_same_tag_alias_identical_authority(self):
        atlas,_=a.make_atlas("A")
        d={}
        for x in s.sources("A"):
            _,g=a.direction(atlas,x,"opaque")
            for r in g["explicit_source_authority"]:
                d.setdefault(r["tag"],set()).add(r["anchor_digest"])
        self.assertEqual(len(d),4);self.assertTrue(all(len(v)==1 for v in d.values()))
        self.assertEqual(len({next(iter(v))for v in d.values()}),4)
    def test_no_hidden_target_in_source_and_no_selected_role(self):
        for phase in("A","B"):
            truth=s.teacher_inventory(phase)
            for x in s.sources(phase):
                self.assertNotIn(truth[x.source_id].encode(),x.raw)
                f=s.parse(x.raw)
                self.assertIsNotNone(f);self.assertFalse(hasattr(f,"target"))
                self.assertEqual(len(f.participants),2)
                if x.split=="train":
                    self.assertEqual(f.participants[0].identity.resolve(f.raw),f.participants[1].identity.resolve(f.raw))
        for x in s.negatives():self.assertIsNone(s.parse(x.raw))
    def test_ephemeral_source_id_not_identity_feature(self):
        atlas,_=a.make_atlas("A");x=s.sources("A")[0];y=dataclasses.replace(x,source_id="unrelated-group")
        u,g=a.direction(atlas,x,"opaque");v,h=a.direction(atlas,y,"opaque")
        self.assertTrue(np.array_equal(u,v));self.assertEqual([r["anchor_digest"]for r in g["explicit_source_authority"]],[r["anchor_digest"]for r in h["explicit_source_authority"]])
    def test_same_angle_norm_control(self):
        atlas,_=a.make_atlas("A");x=s.sources("A")[-1]
        q=np.random.default_rng(42).normal(size=64).astype(np.float32)
        d,_=a.direction(atlas,x,"opaque");e,_=a.direction(atlas,x,"opaque_sham")
        self.assertTrue(np.array_equal(d,e))
        u,r=transport(q,d,"opaque");v,sham=transport(q,e,"sham")
        self.assertAlmostEqual(r["actual_angle"],.35,places=6);self.assertAlmostEqual(sham["actual_angle"],.35,places=6);self.assertAlmostEqual(r["norm_after"],sham["norm_after"],places=5)
        self.assertFalse(np.array_equal(u,v))
if __name__=="__main__":unittest.main(verbosity=2)
