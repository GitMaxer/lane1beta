import unittest
from experiments.knowledge_core_unification.purple_vsa2_semantic_coordinates_p136.address import Registry
class RegistryTests(unittest.TestCase):
    def test_separate_context_sense_scope_time(self):
        r=Registry("one","relation",("a","b"));pin=r.digest()
        x=r.key("plain","ctx",0,"a","agent",expected_schema=pin)
        y=r.key("plain","ctx",0,"b","agent",expected_schema=pin)
        z=r.key("plain","other",0,"a","agent",expected_schema=pin)
        self.assertEqual(len({x,y,z}),3)
        self.assertNotEqual(x,r.key("imagined","ctx",0,"a","agent",expected_schema=pin))
        self.assertNotEqual(x,r.key("plain","ctx",1,"a","agent",expected_schema=pin))
        other=Registry("two","relation",("a","b"))
        self.assertNotEqual(x,other.key("plain","ctx",0,"a","agent",expected_schema=other.digest()))
        with self.assertRaises(ValueError):r.coordinate("ctx","unknown",expected_schema=pin)
        with self.assertRaises(ValueError):r.coordinate("ctx","a",expected_schema="0"*64)
        with self.assertRaises(ValueError):Registry("one","relation",("b","a"))
