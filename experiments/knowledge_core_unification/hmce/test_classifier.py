import importlib.util
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from classifier import Atlas, Observation, AXES, LABELS, PARAMETER_FIELDS, fields, typed_distance
from experiment import build, PANEL
from scope import Scope, ScopeObservation
from scope_probe import build_scope

def signs(atlas, raw):
    return {c.label:c.sign for c in atlas.profile(raw).units[0].cells}

class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=build(7409)
        cls.atlas=Atlas(cls.rows)

    def test_schema(self):
        self.assertEqual(len(LABELS),64)
        self.assertEqual(len(set(LABELS)),64)
        self.assertEqual(sum(len(x) for _,x in PARAMETER_FIELDS),64)
        self.assertTrue(all(len(x)==8 for _,x in AXES))

    def test_unknown_not_absent(self):
        p=Atlas().profile(b"anything")
        values,mask=p.geometry()
        self.assertEqual(sum(sum(row) for row in mask),0)
        self.assertEqual(len(p.lacunae()),64)
        self.assertEqual(typed_distance(p,p),(None,0,0))
        self.assertFalse(p.authority or p.execution_permitted)

    def test_geometry_and_utf8_occurrence(self):
        raw="  Привет; 東京\n épistème".encode()
        self.assertEqual([raw[a:b].decode() for a,b in fields(raw)],["Привет","東京","épistème"])
        p=self.atlas.profile(b"a hub connects distinct clusters")
        x,m=p.geometry()
        self.assertEqual((len(x),len(x[0]),len(m),len(m[0])),(8,8,8,8))
        self.assertEqual(signs(self.atlas,b"a hub connects distinct clusters")["topology.hub"],1)
        self.assertEqual(signs(self.atlas,b"a hub connects distinct clusters")["topology.leaf"],-1)
        self.assertEqual(typed_distance(p,p)[0],0.)

    def test_independent_multilabel_not_softmax(self):
        # Same group/axis, two overlapping categories are permitted.
        rows=[]
        for i,r in enumerate(self.rows):
            lab=dict(r.labels)
            if "topology.hub" in lab:
                rows.append(replace(r,labels=r.labels+(("topology.bridge",lab["topology.hub"]),)))
        a=Atlas(rows)
        s=signs(a,b"a hub connects distinct clusters")
        self.assertEqual((s["topology.hub"],s["topology.bridge"]),(1,1))

    def test_missing_annotation_does_not_train_negative(self):
        rows=[replace(r,labels=(("topology.hub",1),)) for r in self.rows
              if dict(r.labels).get("topology.hub")==1]
        a=Atlas(rows)
        self.assertTrue(all(x==0 for x in signs(a,b"a hub links several clusters").values()))

    def test_duplicate_group_cannot_supply_independence(self):
        rows=[replace(r,group=r.split) for r in self.rows]
        a=Atlas(rows)
        self.assertEqual(sum(x.ready for x in a._channels.values()),0)

    def test_conflict_and_retract(self):
        a=Atlas(self.rows);r=next(r for r in self.rows if dict(r.labels).get("topology.hub")==1)
        p=a.profile(r.raw)
        conflict=Observation("conflict","independent",0,"fit",r.raw,(("topology.hub",-1),))
        a.observe(conflict)
        self.assertFalse(a.current(r.raw,p))
        c=a.profile(r.raw).units[0].cells[LABELS.index("topology.hub")]
        self.assertEqual(c.status,"conflict")
        a.retract(conflict.source,1)
        self.assertNotEqual(a.profile(r.raw).units[0].cells[LABELS.index("topology.hub")].status,"conflict")
        with self.assertRaises(ValueError): a.observe(conflict)

    def test_revision_invalidates_local_only(self):
        a=Atlas(self.rows);r=next(r for r in self.rows if "time.archive" in dict(r.labels))
        old={k:(id(c),c.pin) for k,c in a._channels.items()}
        a.observe(replace(r,revision=1,raw=r.raw+b"!"))
        self.assertNotEqual(a._channels["time.archive"].pin,old["time.archive"][1])
        self.assertEqual((id(a._channels["topology.hub"]),a._channels["topology.hub"].pin),old["topology.hub"])
        self.assertEqual(sum(a._channels[k].pin!=p for k,(_,p) in old.items()),2)

    def test_leakage_and_atomic_failure(self):
        a=Atlas(self.rows);r=self.rows[0];pin=a.pin
        for invalid in [replace(r,revision=7),replace(r,revision=1,group="new"),
                        replace(r,source="other",split="fit" if r.split=="cal" else "cal"),
                        replace(r,revision=1,labels=(("invalid",1),)),
                        replace(r,revision=1,raw=b"\xff")]:
            with self.assertRaises((ValueError,UnicodeError)):a.observe(invalid)
            self.assertEqual(a.pin,pin)
        a.observe(r)
        self.assertEqual(a.pin,pin)

    def test_stale_and_forged_receipt(self):
        a=Atlas(self.rows);raw=b"a hub connects distinct clusters";p=a.profile(raw)
        self.assertTrue(a.current(raw,p))
        self.assertFalse(a.current(raw+b"!",p))
        self.assertFalse(a.current(raw,replace(p,authority=True)))
        r=self.rows[0];a.retract(r.source,1)
        self.assertFalse(a.current(raw,p))

    def test_calibration_withhold_not_negative(self):
        a=Atlas(build(7409,guarded=True))
        c=a.profile(b"two cups sit on a blue table").units[0].cells
        self.assertTrue(all(x.sign==0 for x in c))
        with self.assertRaises(ValueError):
            a.observe(Observation("bad","bad",0,"fit",b"input",(("topology.hub",0),)))

    def test_order_invariant(self):
        a=Atlas(self.rows);b=Atlas(list(reversed(self.rows)))
        self.assertEqual(a.pin,b.pin)
        self.assertEqual(a.profile(b"a hub connects distinct clusters"),b.profile(b"a hub connects distinct clusters"))

    def test_scope_veto_only_selected_unit(self):
        scope=build_scope();atlas=self.atlas;raw=b"a hub connects distinct clusters; if a hub connects distinct clusters"
        r=scope.apply(atlas,raw)
        self.assertFalse(r["authority"] or r["execution_permitted"])
        self.assertFalse(r["vetoes"][0])
        self.assertTrue(r["vetoes"][1])
        self.assertEqual(r["source_profile"].units[0],r["scoped_profile"].units[0])
        self.assertTrue(all(not c.sign for c in r["scoped_profile"].units[1].cells))
        self.assertTrue(scope.current(atlas,raw,r))
        self.assertFalse(scope.current(atlas,raw+b"!",r))

    def test_scope_duplicate_group_does_not_qualify(self):
        data=[ScopeObservation(str(i),split,split,b"if a unit exists",False)
              for i,split in enumerate(("fit","fit","cal","cal"))]
        self.assertEqual(Scope(data).patterns,())

    def test_scope_refuses_overlap(self):
        a=ScopeObservation("a","group","fit",b"if a unit exists",False)
        b=ScopeObservation("b","group","cal",b"if a tree exists",False)
        with self.assertRaises(ValueError): Scope([a,b])

    def test_scope_no_silent_polarity_flip(self):
        scope=build_scope();r=scope.apply(self.atlas,b"this is not a hub and links no clusters")
        before=r["source_profile"].units[0].cells
        after=r["scoped_profile"].units[0].cells
        self.assertTrue(r["vetoes"][0])
        for a,b in zip(before,after):
            self.assertEqual(a.witness_pins,b.witness_pins)
            self.assertEqual(b.sign,0)
            self.assertEqual(a.score,b.score)

    def test_exact_input_compiler_compatibility(self):
        p=Path(__file__).resolve().parents[1]/"input_compiler"/"compiler.py"
        self.assertEqual(sha256(p.read_bytes()).hexdigest(),"2dc43c0c702dcf72232a6f1b808268be73f9bbf493ebd72444ee5942f172fdc5")
        spec=importlib.util.spec_from_file_location("pinned_ukc_input_compiler",p)
        base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
        obs,cases=base.build();compiler=base.Compiler(obs)
        self.assertEqual(len(cases),132)
        for kind,x,supported in cases:
            raw=x.raw if isinstance(x,base.Observation) else x
            before=compiler.compile(raw)
            combined=self.atlas.typed_role_candidate(raw,compiler)
            self.assertEqual(before,combined["role_candidate"])
            self.assertEqual(combined["typed_profile"].raw_sha256,sha256(raw).hexdigest())
            self.assertFalse(combined["authority"] or combined["execution_permitted"])

if __name__=="__main__":
    unittest.main(verbosity=2)
