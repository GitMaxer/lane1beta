"""Pure structural filter, no held outcome or truth input."""
import unittest
from pathlib import Path
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from frozen_voi_shadow import load_frozen
    from frozen_voi_zero_filter_shadow import suggest_filtered
finally:
    _sys.path.pop(0)
HERE=Path(__file__).parent
def feature(role,upper,guaranteed=0):
    guard=int(role=='mode')
    return dict(role=role,reach=1,completion=1.0,cheapest=600,pair=0,guard=guard,guaranteed=guaranteed,terminal=guaranteed if not guard else 0,guard_paths=upper if guard else 0,guard_total=2 if guard else 0,upper=upper)
class Filter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.raw=load_frozen(HERE/'U16_FROZEN_SWITCH_POLICY.json')
    def test_exact_zero_excluded_without_predicting_gain(self):
        z=feature('mode',0);p=feature('a',1)
        for learn in (False,True):
            x=suggest_filtered((z,p),self.raw,learn=learn)
            self.assertEqual((x.baseline_index,x.suggested_index),(1,1))
            self.assertFalse(any((x.authoritative_current_view,x.hkb_write_permitted,x.execution_permitted,x.production_admitted)))
    def test_all_zero_can_abstain_never_promote(self):
        f=feature('mode',0)
        x=suggest_filtered((f,),self.raw,learn=True)
        self.assertIsNone(x.suggested_index);self.assertEqual(x.status,'shadow_abstain')
        self.assertEqual(x.inference_work,10)
    def test_inconsistent_bound_and_tampered_frozen_bytes_refused(self):
        f=feature('a',0) # body upper must equal independently visible reach
        with self.assertRaises(ValueError):suggest_filtered((f,),self.raw)
        with self.assertRaises(ValueError):suggest_filtered((feature('mode',0),),self.raw+b' ')
        with self.assertRaises(ValueError):suggest_filtered((),self.raw,learn='yes')
if __name__=='__main__':unittest.main()
