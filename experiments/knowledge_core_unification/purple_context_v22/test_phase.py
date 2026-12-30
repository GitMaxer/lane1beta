import sys,unittest,contextlib
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"purple_context_v19"))
from phase import qualified_phase
@contextlib.contextmanager
def hook(o,k,f):
    old=getattr(o,k);setattr(o,k,f)
    try:yield
    finally:setattr(o,k,old)
class Fake:
    def __init__(self,lp):
        self.lp=lp;self.frame=None;self.c=NS(_language_token_components=lambda q,p,pos:lp.ANGLE)
    def core(self):return self.c
    @contextlib.contextmanager
    def scope(self):yield
class Tests(unittest.TestCase):
    def test_exact_true_positions_and_restore(self):
        lp=NS(ANGLE=.125);s=Fake(lp);rt=NS(NativeTokenScope=Fake);old=Fake.scope
        with qualified_phase(rt,lp,hook,.65,.1875):
            with s.scope():
                self.assertEqual(s.c._language_token_components(None,[],0),.65)
                self.assertEqual(s.c._language_token_components(None,[3],1),.1875)
                self.assertEqual(lp.ANGLE,.125)
        self.assertIs(Fake.scope,old)
    def test_invalid_position_refusal(self):
        lp=NS(ANGLE=.125);s=Fake(lp);rt=NS(NativeTokenScope=Fake)
        with qualified_phase(rt,lp,hook,.65,.125),s.scope():
            with self.assertRaises(RuntimeError):s.c._language_token_components(None,[3],0)
    def test_restore_after_exception(self):
        lp=NS(ANGLE=.125);s=Fake(lp);rt=NS(NativeTokenScope=Fake)
        def fail(*a):raise ValueError("native error")
        s.c._language_token_components=fail
        with qualified_phase(rt,lp,hook,.125,.65),s.scope():
            with self.assertRaises(ValueError):s.c._language_token_components(None,[3],1)
            self.assertEqual(lp.ANGLE,.125)
    def test_refuse_competing_angle(self):
        lp=NS(ANGLE=.1875);s=Fake(lp);rt=NS(NativeTokenScope=Fake)
        lp.ANGLE=.125
        with qualified_phase(rt,lp,hook,.65,.125),s.scope():
            lp.ANGLE=.1875
            with self.assertRaises(RuntimeError):s.c._language_token_components(None,[],0)
            lp.ANGLE=.125
if __name__=="__main__":unittest.main()
