"""Disposable integration scope restoration; no Flat owner/training."""
import unittest
import relation_token as rt
from preparation import instrument,_ORIGINAL

class ScopeTests(unittest.TestCase):
    def tearDown(self):self.assertIs(rt.NativeTokenScope.scope,_ORIGINAL)
    def test_exact_restore(self):
        with instrument():self.assertIsNot(rt.NativeTokenScope.scope,_ORIGINAL)
    def test_exception_restore(self):
        with self.assertRaisesRegex(RuntimeError,'injected'):
            with instrument(withhold=True):raise RuntimeError('injected')
    def test_nested_refused(self):
        with instrument():
            current=rt.NativeTokenScope.scope
            with self.assertRaisesRegex(RuntimeError,'unwrapped'):
                with instrument():pass
            self.assertIs(rt.NativeTokenScope.scope,current)
    def test_nonboolean_arm_refused(self):
        with self.assertRaises(RuntimeError):
            with instrument(withhold=1):pass
if __name__=='__main__':unittest.main()
