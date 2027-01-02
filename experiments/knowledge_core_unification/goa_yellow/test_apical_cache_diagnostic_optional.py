"""Current stock apical-cache allocator diagnostics; no physical simulation."""
import importlib.util,os,sys,unittest,random
from pathlib import Path
from unittest.mock import patch

@unittest.skipUnless(os.environ.get('GOA_RUN_STOCK_NATIVE')=='1','opt-in stock CPU runtime test; set GOA_RUN_STOCK_NATIVE=1')
class ApicalCacheDiagnosticOptional(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec('torch') is None:self.skipTest('PyTorch CPU runtime unavailable')
        import torch,numpy as np
        fixture_path=os.environ.get('GOA_STOCK_TEST_DIR')
        if fixture_path is None:
            fixture_path=next((str(p/'tests') for p in Path(__file__).resolve().parents if (p/'tests/test_nightlab_round04_apical_cache.py').is_file()),None)
        if fixture_path is None or not (Path(fixture_path)/'test_nightlab_round04_apical_cache.py').is_file():self.skipTest('stock cache fixture not available in sparse checkout')
        if fixture_path not in sys.path:sys.path.insert(0,fixture_path)
        random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.set_num_threads(1)
    def test_allocator_only_diagnostic_after_real_fallback_hit(self):
        from test_nightlab_round04_apical_cache import fixture
        from ziwago.organism.trainer_handoff import data_sha256
        from .apical_cache_diagnostic import capture_requalified_cache as capture,compare_requalified_cache as compare
        core,ro,_,q=fixture();ticks=core.chemistry.tick
        def deny(*a,**kw):raise AssertionError('apical cache diagnostic attempted physical tick')
        with patch.object(type(core.life),'tick',deny):
            a=capture(core,q);self.assertEqual((a.fallback_calls,a.subsequent_hit_calls),(1,0))
            self.assertEqual(a.allocator_fields,12)
            before=data_sha256(core.export_runtime_state())
            with self.assertRaisesRegex(ValueError,'no exact stock fallback'):capture(core,q) # already-hot refusal
            self.assertEqual(data_sha256(core.export_runtime_state()),before)
            # Exact-content fresh tensor invalidates current weakref/allocator
            # admission. This is a disposable fixture, not runtime patching.
            old=ro.w_ca3_attractors;ro.w_ca3_attractors=old.clone()
            self.assertIsNot(old,ro.w_ca3_attractors);self.assertEqual(data_sha256(old),data_sha256(ro.w_ca3_attractors))
            b=capture(core,q);c=compare(a,b)
            self.assertFalse(c.full_raw_post_equal);self.assertTrue(c.diagnostic_post_equal)
            self.assertTrue(c.same_dependency_content and c.same_query_receipt_threshold_clock)
            self.assertFalse(c.physical_equivalence_qualified);self.assertFalse(c.execution_permitted)
            good=core.export_runtime_state();raw=data_sha256(good)
            core.load_runtime_state(good,remove_missing_attributes=True)
            self.assertEqual(data_sha256(core.export_runtime_state()),raw)
            d=capture(core,q) # restored dict cannot reuse previous live proof
            self.assertEqual(d.raw_before_sha,raw);self.assertTrue(compare(b,d).diagnostic_post_equal)
            print('GOA_APICAL_ALLOCATOR_DIAG',dict(fallbacks=3,hits=3,hot_refused=True,raw_equal=c.full_raw_post_equal,diagnostic_equal=c.diagnostic_post_equal,restore_pre_exact=d.raw_before_sha==raw,physical_ticks=0))
        self.assertEqual(core.chemistry.tick,ticks);self.assertEqual(core.moe_cortex.global_clock_tick,ticks)

    def test_forged_cache_and_semantic_or_version_change_are_not_masked(self):
        from test_nightlab_round04_apical_cache import fixture
        from ziwago.organism.trainer_handoff import data_sha256
        from .apical_cache_diagnostic import capture_requalified_cache as capture,compare_requalified_cache as compare
        core,ro,_,q=fixture();ticks=core.chemistry.tick
        def deny(*a,**kw):raise AssertionError('apical cache diagnostic attempted physical tick')
        with patch.object(type(core.life),'tick',deny):
            a=capture(core,q);good=core.export_runtime_state()
            # Stock snapshot retains the same valid stamp but forged trace.
            forged=core.export_runtime_state();forged['core']['_apical_episode_cache']['trace'][0]=99
            fsha=data_sha256(forged);core.load_runtime_state(forged,remove_missing_attributes=True)
            self.assertEqual(data_sha256(core.export_runtime_state()),fsha)
            f=capture(core,q)
            self.assertEqual(f.raw_before_sha,fsha);self.assertNotEqual(f.raw_after_sha,fsha)
            self.assertEqual(core._apical_episode_cache['trace'],[3,4,5]);self.assertTrue(compare(a,f).diagnostic_post_equal)
            ro=core.dendritic_plateau_readout
            # Threshold changes the actual readout decision: never normalize.
            ro.apical_min_resonance=.995;b=capture(core,q)
            self.assertEqual(core._apical_episode_cache['trace_status'],'below_resonance_threshold')
            self.assertFalse(compare(f,b).diagnostic_post_equal)
            ro.apical_min_resonance=.985;c=capture(core,q)
            self.assertEqual(core._apical_episode_cache['trace'],[3,4,5])
            # Value-preserving version increment is retained: same content
            # and same receipt aren't enough for diagnostic equality.
            old_values=data_sha256(ro.w_ca3_attractors);ro.w_ca3_attractors.add_(0)
            self.assertEqual(data_sha256(ro.w_ca3_attractors),old_values)
            d=capture(core,q);cd=compare(c,d)
            self.assertTrue(cd.same_dependency_content and cd.same_query_receipt_threshold_clock)
            self.assertFalse(cd.diagnostic_post_equal)
            ro.upsert_episode_trace(0,[8,9]);e=capture(core,q)
            self.assertEqual(core._apical_episode_cache['trace'],[8,9])
            self.assertFalse(compare(d,e).diagnostic_post_equal)
            print('GOA_APICAL_INVALIDATION',dict(forged_restore_exact=True,forged_before_not_equivalent=True,recovered_only=True,threshold_not_masked=True,version_not_masked=True,trace_content_not_masked=True,physical_ticks=0))
        self.assertEqual(core.chemistry.tick,ticks);self.assertEqual(core.moe_cortex.global_clock_tick,ticks)
