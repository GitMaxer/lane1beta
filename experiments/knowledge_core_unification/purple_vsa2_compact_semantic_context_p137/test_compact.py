import unittest
from experiments.knowledge_core_unification.purple_vsa2_compact_semantic_context_p137.compact import Registry
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.relation_example import event
from experiments.knowledge_core_unification.hkb.superposition import _probe
class CompactTests(unittest.TestCase):
    def test_exact_address_and_factual_scope(self):
        r=Registry("owner","rel",("x","y"),("a","b"));p=r.digest()
        body=KnowledgeBody("owner",["agent","target"],{"rel":("agent","patient")})
        ctx=r.coordinate("x","a",expected_schema=p)
        for group in ("one","two"):
            body.write(event("e",group,"agent","rel","target",scope="plain",context=ctx,time=0))
        def report(scope,context,time,sense):
            return body.read(_probe(r.key(scope,context,time,sense,"agent",expected_schema=p)).wire())
        self.assertEqual(report("plain","x",0,"a").identity,"target")
        for args in (("plain","x",0,"b"),("plain","y",0,"a"),("reported","x",0,"a"),("plain","x",1,"a")):
            self.assertEqual(report(*args).status,"unknown")
        q=r.extend(contexts=("z",),senses=("c",),expected_schema=p)
        self.assertEqual(q.coordinate("x","a",expected_schema=q.digest()),ctx)
        self.assertNotEqual(q.coordinate("z","a",expected_schema=q.digest()),ctx)
        dead=q.retire("a",expected_schema=q.digest())
        with self.assertRaises(ValueError):dead.coordinate("x","a",expected_schema=dead.digest())
        with self.assertRaises(ValueError):dead.extend(senses=("a",),expected_schema=dead.digest())
        with self.assertRaises(ValueError):dead.coordinate("x","c",expected_schema=p)
        self.assertEqual(Registry.restore(dead.snapshot()),dead)
        with self.assertRaises(ValueError):Registry.restore(dead.snapshot().replace(b"compact-context.v1",b"compact-context.v2"))
