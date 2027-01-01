import unittest
from types import SimpleNamespace as S
from gate import CommittedPath
class Path(unittest.TestCase):
    def make(self):
        p=CommittedPath();p.begin()
        r=dict(stage='relation_token_result',eventful=True,source='current',pos=0,prefix=[],raw_winner=37,clock_after=4)
        f=S(source_id='current',pos=1,prefix=(37,),clock=4)
        return p,r,f
    def test_exact_native_prefix_only(self):
        p,r,f=self.make();p.observe(r);self.assertTrue(p.matches(f))
    def test_wrong_prefix_or_clock(self):
        p,r,f=self.make();p.observe(r)
        f.prefix=(38,);self.assertFalse(p.matches(f))
        f.prefix=(37,);f.clock=5;self.assertFalse(p.matches(f))
    def test_no_event_or_source_mismatch(self):
        p,r,f=self.make();r['eventful']=False;p.observe(r);self.assertFalse(p.matches(f))
        r['eventful']=True;r['source']='foreign';p.observe(r);self.assertFalse(p.matches(f))
    def test_observed_eos_closed(self):
        p,r,f=self.make();r['raw_winner']=50256;f.prefix=(50256,);p.observe(r);self.assertFalse(p.matches(f))
    def test_obsolete_generation(self):
        p,r,f=self.make();p.observe(r);p.end();self.assertFalse(p.matches(f));p.begin();self.assertFalse(p.matches(f))
    def test_nested_generation(self):
        p,r,f=self.make()
        with self.assertRaises(RuntimeError):p.begin()
    def test_expected_and_output_scores_ignored(self):
        p,r,f=self.make();r.update(expected=[3,50256],target=7,score_f32_b64='not inspected')
        p.observe(r);self.assertTrue(p.matches(f))
if __name__=='__main__':unittest.main()
