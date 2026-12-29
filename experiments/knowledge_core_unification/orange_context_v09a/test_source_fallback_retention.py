import unittest
from types import SimpleNamespace
from source_fallback_retention import retain_ordered_cue,FallbackRetention
class TestSourceFallbackRetention(unittest.TestCase):
    def test_exact_position(self):self.assertEqual(retain_ordered_cue([1,2,3,4],[1,4],[2,3]),([1,2,3,4],[1,2]))
    def test_noop(self):self.assertEqual(retain_ordered_cue([1,2,3],[1,2],[2]),([1,2],[]))
    def test_missing_cue(self):self.assertIsNone(retain_ordered_cue([1,2,3],[1,3],[4]))
    def test_repeated_cue(self):self.assertIsNone(retain_ordered_cue([1,2,1],[2],[1]))
    def test_partial_duplicate_filter(self):self.assertIsNone(retain_ordered_cue([1,2,1],[1,2],[2]))
    def test_unordered_filter(self):self.assertIsNone(retain_ordered_cue([1,2,3],[3,1],[2]))
    def test_invalid_token(self):self.assertIsNone(retain_ordered_cue([1,50256,3],[1],[3]))
    def test_retain_only_observed_cue(self):self.assertEqual(retain_ordered_cue([7,4,8,2,9],[7,9],[8]),([7,8,9],[2]))
    def source(self,current=True,valid=True):
        def forbidden(*args):raise AssertionError("source-only geometry must not query fact registry")
        return SimpleNamespace(_source_valid=valid,_current_source=lambda:current,declaration=SimpleNamespace(raw=b"source",operation="partner"),ids=(1,2,3),cue=SimpleNamespace(role="giver"),context=object(),query_registry=object(),fact_registry=SimpleNamespace(qualify=forbidden),_spans={"giver":(2,)})
    def test_source_only_never_fact_lookup(self):
        rec=[];f=FallbackRetention(self.source(),None,rec,'source_only');self.assertEqual(f('source',[1,2,3],[1,3]),[1,2,3]);self.assertEqual(rec[0]['fact_status'],'NOT_REQUESTED')
    def test_source_only_stale_noop(self):
        rec=[];f=FallbackRetention(self.source(current=False),None,rec,'source_only');self.assertEqual(f('source',[1,2,3],[1,3]),[1,3]);self.assertFalse(rec[0]['added_positions'])
    def test_source_only_wrong_raw_noop(self):
        rec=[];f=FallbackRetention(self.source(),None,rec,'source_only');self.assertEqual(f('other',[1,2,3],[1,3]),[1,3]);self.assertFalse(rec[0]['added_positions'])
    def test_fact_mode_unknown_noop(self):
        s=self.source();s.fact_registry=SimpleNamespace(qualify=lambda *a:('UNKNOWN',None));rec=[];f=FallbackRetention(s,None,rec,'fact');self.assertEqual(f('source',[1,2,3],[1,3]),[1,3]);self.assertEqual(rec[0]['fact_status'],'UNKNOWN')
if __name__=='__main__':unittest.main()
