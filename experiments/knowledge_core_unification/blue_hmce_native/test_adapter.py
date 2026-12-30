import dataclasses,math,unittest
import numpy as np
import source_panel as s
import native_adapter as a

class LiteralGeometry(unittest.TestCase):
    def test_inventory_and_no_teacher_in_parser(self):
        for phase in s.FACETS:
            ss=s.sources(phase);self.assertEqual(len(ss),24)
            self.assertEqual(len({x.raw for x in ss}),24)
            self.assertEqual(len([x for x in ss if x.split=="heldout"]),8)
            truth=s.teacher_inventory(phase)
            for x in ss:
                f=s.parse(x.raw);self.assertIsNotNone(f)
                self.assertEqual(len(f.participants),2)
                self.assertFalse(hasattr(f,"target"))
                if phase=="B":self.assertNotIn(truth[x.source_id].encode(),x.raw)
                ident={p.identity.resolve(x.raw).decode()for p in f.participants}
                self.assertEqual(len(ident),2)
        for x in s.negatives():self.assertIsNone(s.parse(x.raw))
    def test_source_disjoint_cal_and_fit(self):
        for phase in s.FACETS:
            fit=s.fit_partition(phase)
            self.assertEqual(sum(k=="fit"for _,k in fit),12)
            self.assertEqual(sum(k=="cal"for _,k in fit),4)
            self.assertTrue(all(x.split=="train"for x,_ in fit))
            self.assertFalse(set(x.source_id for x,_ in fit)&set(x.source_id for x in s.sources("B"if phase=="A"else"A")))
    def test_parse_grammar_rejects_bad_sources(self):
        x=s.sources("A")[0]
        self.assertIsNone(s.parse(x.raw.replace(b" mass 3 ",b" mass 93 ")))
        self.assertIsNone(s.parse(x.raw+b" Actually false."))
        self.assertIsNone(s.parse(x.raw.replace(b"Oscar",b"Clara")))
    def test_role_order_from_source(self):
        # The same two grammatical participants under active/passive rewrite;
        # actual physical order reversed in template1.
        x,y=s.sources("A")[:2]
        px,py=s.parse(x.raw),s.parse(y.raw)
        self.assertEqual([p.identity.resolve(px.raw)for p in px.participants],[p.identity.resolve(py.raw)for p in py.participants])
        self.assertLess(px.participants[0].identity.start,px.participants[1].identity.start)
        self.assertGreater(py.participants[0].identity.start,py.participants[1].identity.start)
    def test_fit_and_actual_geometry_receipts(self):
        atlas,report=a.make_atlas("A")
        self.assertEqual(report["summary"]["fit_sources"],12)
        self.assertEqual(report["summary"]["cal_sources"],4)
        self.assertEqual(report["summary"]["fit_rows"],24)
        self.assertEqual(report["summary"]["cal_rows"],8)
        x=s.sources("A")[0]
        _,obs=a.observations(x)
        self.assertEqual(len(obs),2)
        self.assertEqual(len(obs[0].a),1)
        self.assertEqual(len(obs[0].b),2)
        self.assertNotEqual(obs[0].identity,obs[1].identity)
        self.assertTrue(all(r["split"]in("fit","cal")for r in report["source_receipts"]))
        # Atlas immutable during inference/unknown-held evaluation.
        pin=atlas.summary()["model_sha"]
        for y in s.sources("B")+tuple(z for z in s.sources("A")if z.split=="heldout"):
            d,g=a.direction(atlas,y,"adaptive")
            self.assertEqual(g["model_sha"],pin)
            self.assertAlmostEqual(float(np.linalg.norm(d)),1.,places=7)
        self.assertEqual(atlas.summary()["model_sha"],pin)
    def test_no_source_id_direction_steering(self):
        atlas,_=a.make_atlas("A")
        x=s.sources("A")[0]
        y=dataclasses.replace(x,source_id="arbitrary-label-no-answer")
        d,_=a.direction(atlas,x,"adaptive");e,_=a.direction(atlas,y,"adaptive")
        self.assertTrue(np.array_equal(d,e))
    def test_matched_angle_and_norm(self):
        atlas,_=a.make_atlas("A")
        x=s.sources("B")[5]
        q=np.random.default_rng(42).normal(size=64).astype(np.float32)
        d,_=a.direction(atlas,x,"adaptive")
        qnorm=float(np.linalg.norm(q.astype(np.float64)))
        n=q.astype(np.float64)/qnorm
        outs={}
        for mode in a.MODES[1:]:
            di,_=a.direction(atlas,x,mode)
            v,r=a.transport(q,di,mode)
            self.assertEqual(v.dtype,np.float32)
            self.assertEqual(v.shape,(64,))
            self.assertLess(abs(r["actual_angle"]-a.ANGLE),2e-6)
            self.assertLess(abs(np.linalg.norm(v.astype(np.float64))/qnorm-1),2e-6)
            outs[mode]=v.astype(np.float64)/qnorm
        p=outs["adaptive"]-math.cos(a.ANGLE)*n
        z=outs["sham"]-math.cos(a.ANGLE)*n
        self.assertLess(abs(float((p/np.linalg.norm(p))@(z/np.linalg.norm(z)))),2e-6)
    def test_role_binding_vs_static(self):
        atlas,_=a.make_atlas("A")
        xx=s.sources("A");x=xx[0];y=xx[4] # same pair, different orientation, same question
        u,_=a.direction(atlas,x,"static");v,_=a.direction(atlas,y,"static")
        self.assertTrue(np.allclose(u,v,atol=1e-8,rtol=0))
        c,_=a.direction(atlas,x,"adaptive");d,_=a.direction(atlas,y,"adaptive")
        self.assertGreater(float(np.linalg.norm(c-d)),.1)
if __name__=="__main__":unittest.main(verbosity=2)
