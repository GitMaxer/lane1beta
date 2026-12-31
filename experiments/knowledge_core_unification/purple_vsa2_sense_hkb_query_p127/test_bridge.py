import unittest
from dataclasses import replace
from experiments.knowledge_core_unification.purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt,Reader
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody

class ReaderTests(unittest.TestCase):
    def test_receipt_requires_observed_exact_fields(self):
        r=LocationReceipt("plain","lab",0,"a"*64,"b"*64)
        with self.assertRaises(ValueError):replace(r,origin="inferred")
        with self.assertRaises(ValueError):replace(r,time=-1)
        with self.assertRaises(ValueError):replace(r,view_sha="not-a-pin")
    def test_empty_owner_and_stale_compile(self):
        core=ExperienceCore(KnowledgeBody("x",["a","b"],{"p":("agent","patient")}),"x",scope="plain")
        r=Reader.compile(core,("p",),expected_owner=core.digest())
        self.assertEqual(r.owner_sha,core.digest())
        self.assertEqual(r.m256.pages,())
        self.assertEqual(r.m512.pages,())
        with self.assertRaises(ValueError):Reader.compile(core,("p",),expected_owner="0"*64)
