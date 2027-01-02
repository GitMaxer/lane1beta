"""Adapter-specific namespace, exact frame association and legacy refusal."""
import unittest
import pickle
from unittest.mock import patch
from dataclasses import replace
from ..hkb.body import KnowledgeBody
from .cross_space import Receipt
from .cross_space_robust import align_consensus,project_consensus_current
from .cross_space_witness import WitnessRequest,witness_current
from .cross_space_ranked import align_ranked
from .cross_space_capsule import dump_ranked_capsule,restore_ranked_capsule
from .cross_space_influence import certify_influence_current,project_influence_current
from .cross_space_stable_subspace import certify_stable_current,project_stable_current
from .exact_scope import exact_atlas_equal,exact_atlas_sha
from .test_cross_space import world
from .test_cross_space_ranked import rectangular_world

def forge_point_frame(atlas,key,anchor):
    region=atlas.region(key);p=region.point(anchor);receipt=p.evidence[0]
    # Preserve original packet and receipt list, change only its frame
    # association at the individual point. v1 packet-only point wire
    # omitted this change; exact comparison must fail regardless.
    fake=Receipt(receipt.packet,replace(receipt.frame,inspected=receipt.frame.inspected+1))
    point=replace(p,evidence=(fake,*p.evidence[1:]))
    forged=replace(region,points=tuple(point if x.anchor==anchor else x for x in region.points))
    return replace(atlas,regions=tuple(forged if x.spec.key==key else x for x in atlas.regions))

class ExactAdapterTests(unittest.TestCase):
    def test_consensus_and_witness_foreign_preflight_and_forged_association(self):
        b,s,a,f,c,h,*_=world(width=2,nfit=12,ncal=4,nhold=6)
        m=align_consensus(a,"left","right",fit_anchors=f,validation_anchors=c,
                          tolerance=.04,calibration_tolerance=.05).candidate
        self.assertIsNotNone(m)
        foreign=replace(m,namespace="foreign")
        req=(WitnessRequest(h[0],s[1].labels,s[1].packets[16]),)
        with patch.object(KnowledgeBody,"read",side_effect=AssertionError("foreign read")):
            out=project_consensus_current(b,a,foreign,(h[0],))
            self.assertEqual(out.status,"foreign_owner_namespace");self.assertEqual(out.hkb_calls,0)
            w=witness_current(b,a,foreign,req)
            self.assertEqual(w.map_status,"foreign_owner_namespace");self.assertEqual(w.witness_hkb_calls,0)
        forged=forge_point_frame(a,"left",f[0])
        self.assertFalse(exact_atlas_equal(a,forged));self.assertNotEqual(exact_atlas_sha(a),exact_atlas_sha(forged))
        out=project_consensus_current(b,forged,m,(h[0],))
        self.assertIn(out.status,("stale_hkb_regions","wrong_map_generation"));self.assertFalse(out.points)
        w=witness_current(b,forged,m,req)
        self.assertEqual(w.witness_hkb_calls,0)

    def test_capsule_exact_manifest_legacy_refusal_cold_current(self):
        b,s,a,f,c,h,*_=rectangular_world(619,ds=6,dt=4,nfit=24,ncal=6,
                    fit_cluster=2,low_intrinsic=True,noise=.008)
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       ranks=(1,2),tolerance=.08,min_cal_coverage=.20).candidate
        blob=dump_ranked_capsule(a,m)
        self.assertTrue(blob.startswith(b"GOARANK2"))
        forged=forge_point_frame(a,"source",f[0])
        with self.assertRaises(ValueError):dump_ranked_capsule(forged,m)
        old=b"GOARANK1"+blob[8:]
        with patch.object(KnowledgeBody,"read",side_effect=AssertionError("legacy read")):
            out=restore_ranked_capsule(b,old)
            self.assertEqual(out.status,"invalid_capsule");self.assertEqual(out.hkb_calls,0)
        exact=KnowledgeBody.restore(b.snapshot());out=restore_ranked_capsule(exact,blob)
        self.assertEqual(out.status,"current_candidate_only");self.assertEqual(out.map.digest,m.digest)

    def test_influence_stable_exact_cal_point_association_and_owner_binding(self):
        b,s,a,f,c,h,*_=rectangular_world(619,ds=6,dt=4,nfit=24,ncal=6,nhold=12,
                    fit_cluster=2,low_intrinsic=True,noise=.008)
        m=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                       ranks=(1,2),tolerance=.08,min_cal_coverage=.20).candidate
        cal=tuple(replace(r,packets=r.packets[30:35])for r in s)
        inf=certify_influence_current(b,a,m,cal,h[:5]).certificate
        stable=certify_stable_current(b,a,m,cal,h[:5]).certificate
        self.assertIsNotNone(inf);self.assertIsNotNone(stable)
        for cert,project,stale in ((inf,project_influence_current,"stale_influence_cal"),
                                  (stable,project_stable_current,"stale_stable_cal")):
            with self.assertRaises(TypeError):pickle.dumps(cert)
            forged=replace(cert,cal_atlas=forge_point_frame(cert.cal_atlas,"source",h[0]))
            out=project(b,a,m,forged,(h[5],))
            self.assertEqual(out.status,stale);self.assertFalse(out.points)
            exact=KnowledgeBody.restore(b.snapshot())
            with patch.object(KnowledgeBody,"read",side_effect=AssertionError("owner read")):
                out=project(exact,a,m,cert,(h[5],))
                self.assertEqual(out.status,"foreign_owner_namespace");self.assertEqual(out.hkb_calls,0)
                bad=replace(cert,namespace="foreign")
                out=project(b,a,m,bad,(h[5],))
                self.assertEqual(out.status,"foreign_owner_namespace");self.assertEqual(out.hkb_calls,0)
            # Same namespace cold body is allowed to explicitly re-certify
            # after exact current read, never to borrow previous proof.
        fresh=certify_influence_current(exact,a,m,cal,h[:5])
        self.assertEqual(fresh.status,"calibrated_candidate_only")
