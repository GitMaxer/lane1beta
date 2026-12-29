"""Pure phase policy + exact current source compilation, no owner."""
import unittest
import relation_token as rt
from relation_phase_scope import phase_policy,compile_scope,scope,ORIGINAL

class Tests(unittest.TestCase):
    def test_phase_and_no_target(self):
        self.assertEqual(phase_policy("context",0,(),"onset","continuation"),(True,False))
        self.assertEqual(phase_policy("context",1,(123,),"onset","continuation"),(False,False))
        self.assertEqual(phase_policy("fact",0,(),"onset","continuation"),(True,False))
        self.assertEqual(phase_policy("fact",1,(123,),"onset","continuation"),(False,True))
        self.assertEqual(phase_policy("fact",1,(456,),"onset","continuation"),(False,True))
        self.assertEqual(phase_policy("fact",0,(),"all","all"),(True,True))
        self.assertEqual(phase_policy("off",0,(),"all","all"),(False,False))
        for args in [("context",True,()),("context",1,()),("context",1,(True,)),("context",1,(50257,)),("context",0,(),"bad","all")]:
            with self.assertRaises(RuntimeError):phase_policy(*args)
    def test_compile_scope_and_restore(self):
        pins=set()
        for t in ("all","onset"):
            for f in ("all","continuation"):
                fn,p=compile_scope(t,f);self.assertEqual(len(p),64);pins.add(p)
                self.assertIs(rt.NativeTokenScope.scope,ORIGINAL)
                with self.assertRaises(KeyError):
                    with scope(t,f)as pp:
                        self.assertEqual(p,pp);self.assertIsNot(rt.NativeTokenScope.scope,ORIGINAL)
                        raise KeyError("test")
                self.assertIs(rt.NativeTokenScope.scope,ORIGINAL)
        self.assertEqual(len(pins),4)

if __name__=="__main__":unittest.main()
