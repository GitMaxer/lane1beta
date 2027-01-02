"""Cold capsule integrity and detached current HKB recomputation."""
import json
from pathlib import Path
import subprocess,sys,tempfile,unittest
import numpy as np

from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .cross_space import extract
from .cross_space_ranked import align_ranked,project_ranked_current,prepare_ranked
from .cross_space_capsule import (
    dump_ranked_capsule,restore_ranked_capsule,manifest,full_receipt_baselines,
    _open,_envelope)
from .test_cross_space_ranked import rectangular_world


class CapsuleTests(unittest.TestCase):
    def make(self):
        b,s,a,f,c,h,*_=rectangular_world()
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       tolerance=.05).candidate
        self.assertIsNotNone(m)
        return b,s,a,f,c,h,m

    def test_exact_cold_recompute_and_no_copied_facts(self):
        b,s,a,f,c,h,m=self.make()
        before=b.dumps()
        blob=dump_ranked_capsule(a,m)
        self.assertEqual(blob,dump_ranked_capsule(a,m))
        doc,size=_open(blob)
        self.assertFalse(doc["execution_permitted"])
        self.assertNotIn("numeric",doc)
        self.assertNotIn("frames",doc)
        for label in ("source","target"):
            self.assertTrue(all(set(q)=={"packet","packet_sha","expected_frame_sha"}
                                for q in doc[label]["queries"]))
        base,full=full_receipt_baselines(a,m)
        self.assertLess(len(blob),len(base))
        self.assertLess(len(blob),len(full))
        clone=KnowledgeBody.restore(b.snapshot())
        res=restore_ranked_capsule(clone,blob)
        self.assertEqual(res.status,"current_candidate_only")
        self.assertEqual(res.map.digest,m.digest)
        self.assertEqual(res.map.support_digest,m.support_digest)
        self.assertEqual(res.raw_manifest_bytes,size)
        self.assertEqual(res.hkb_calls,2*(len(f)+len(c)))
        self.assertFalse(set(h)&{p.anchor for p in res.support_atlas.region("target").points})
        self.assertFalse(set(h)&{p.anchor for p in res.support_atlas.region("source").points})
        np.testing.assert_array_equal(res.map.map.P,m.map.P)
        np.testing.assert_array_equal(res.map.map.Q,m.map.Q)
        np.testing.assert_array_equal(res.map.map.origin,m.map.origin)
        # Re-read current requested source domain; capsule itself does not
        # transport held point coordinates or a prepared lease.
        fresh=extract(clone,tuple(r.spec for r in a.regions))
        self.assertEqual(project_ranked_current(clone,fresh,res.map,h),
                         project_ranked_current(b,a,m,h))
        self.assertEqual(prepare_ranked(clone,fresh,res.map).status,"prepared_numerical_only")
        self.assertEqual(clone.dumps(),before)
        self.assertEqual(b.dumps(),before)
        self.assertEqual(restore_ranked_capsule(b,base).status,"invalid_capsule")
        self.assertEqual(restore_ranked_capsule(b,full).status,"invalid_capsule")

    def test_detached_worker_exact_reconstruction(self):
        b,s,a,f,c,h,m=self.make()
        blob=dump_ranked_capsule(a,m)
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);bp=root/"body.hkb";cp=root/"map.capsule"
            bp.write_bytes(b.snapshot());cp.write_bytes(blob)
            result=subprocess.run([sys.executable,"-m","experiments.knowledge_core_unification.goa_orange.cross_space_capsule",
                "--body",str(bp),"--capsule",str(cp)],check=True,capture_output=True,text=True)
            out=json.loads(result.stdout)
        self.assertEqual(out["status"],"current_candidate_only")
        self.assertEqual(out["support_digest"],m.support_digest)
        self.assertEqual(out["map_digest"],m.digest)
        self.assertEqual(out["numeric_digest"],m.map.digest)
        self.assertFalse(out["execution_permitted"])

    def test_unrelated_and_relevant_source_revision(self):
        b,s,a,f,c,h,m=self.make()
        blob=dump_ranked_capsule(a,m)
        b.revoke(a.region("source").point(h[0]).pins[0])
        r=restore_ranked_capsule(b,blob)
        self.assertEqual(r.status,"current_candidate_only")
        self.assertEqual(r.map.digest,m.digest)
        # Restore capsule doesn't cache permission for the old held point.
        p=project_ranked_current(b,a,r.map,(h[0],h[1]))
        self.assertEqual(p.points[0].status,"stale_projected_point")
        self.assertEqual(p.points[1].status,"partial_overlap_candidate")
        b.revoke(a.region("target").point(c[0]).pins[0])
        r=restore_ranked_capsule(b,blob)
        self.assertEqual(r.status,"stale_support_hkb")
        self.assertIsNone(r.map)

    def test_tampering_checksum_and_forged_manifest(self):
        b,s,a,f,c,h,m=self.make()
        blob=dump_ranked_capsule(a,m)
        for bad in (blob[:-1],blob+b"x",blob[:12]+b"z"+blob[13:]):
            r=restore_ranked_capsule(b,bad)
            self.assertEqual(r.status,"invalid_capsule")
            self.assertEqual(r.hkb_calls,0)
        d=manifest(a,m);d["expected_numeric_sha"]="0"*64
        r=restore_ranked_capsule(b,_envelope(encode(d)))
        self.assertEqual(r.status,"unqualified_map")
        self.assertEqual(r.hkb_calls,2*(len(f)+len(c)))
        d=manifest(a,m);d["source"]["queries"][0]["expected_frame_sha"]="0"*64
        r=restore_ranked_capsule(b,_envelope(encode(d)))
        self.assertEqual(r.status,"stale_support_hkb")
        d=manifest(a,m);d["source"]["queries"][0]["packet_sha"]="0"*64
        r=restore_ranked_capsule(b,_envelope(encode(d)))
        self.assertEqual(r.status,"invalid_capsule")
        self.assertEqual(r.hkb_calls,0)
        d=manifest(a,m);d["execution_permitted"]=True
        self.assertEqual(restore_ranked_capsule(b,_envelope(encode(d))).status,"invalid_capsule")
        # A noncanonical JSON byte sequence is rejected even with a valid
        # recompressed checksum.
        self.assertEqual(restore_ranked_capsule(b,_envelope(b" "+encode(manifest(a,m)))).status,
                         "invalid_capsule")
        foreign=KnowledgeBody("foreign",("x","y"),{"loc":("observer","object")})
        r=restore_ranked_capsule(foreign,blob)
        self.assertEqual(r.status,"foreign_owner_namespace")
        self.assertEqual(r.hkb_calls,0)


if __name__=="__main__":
    unittest.main()
