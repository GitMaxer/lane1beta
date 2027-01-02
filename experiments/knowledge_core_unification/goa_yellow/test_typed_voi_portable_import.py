"""Portable exact class identity; never accept arbitrary lookalike results."""
import unittest
from dataclasses import make_dataclass,fields
from unittest.mock import patch
try:
    from . import typed_voi_advisory as T
    from .frozen_voi_shadow import ShadowSuggestion
    from .frozen_voi_zero_filter_shadow_portable import ShadowSuggestion as PortableSuggestion
    from . import test_typed_voi_advisory as _typed_tests
except ImportError:
    import typed_voi_advisory as T
    from frozen_voi_shadow import ShadowSuggestion
    from frozen_voi_zero_filter_shadow_portable import ShadowSuggestion as PortableSuggestion
    import test_typed_voi_advisory as _typed_tests

class PortableImport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _typed_tests.Typed.setUpClass()
    def test_exact_canonical_class_and_lookalike_rejected(self):
        self.assertIs(T.ShadowSuggestion,ShadowSuggestion)
        self.assertIs(PortableSuggestion,ShadowSuggestion)
        t=_typed_tests.Typed('test_exact_current_switch_without_provider_outcome')
        w,p,ls,pin,qs,req,keys=t.make();a=t.issue(w,p,req,keys)
        real=T.suggest_filtered_guarded
        self.assertEqual(t.call(w,ls,pin,qs,a.authority).status,'qualified_frozen_advisory')
        fake_type=make_dataclass('ShadowSuggestion',[(f.name,f.type) for f in fields(ShadowSuggestion)],frozen=True)
        def forged(*args,**kw):
            x=real(*args,**kw)
            return fake_type(*(getattr(x,f.name) for f in fields(ShadowSuggestion)))
        with patch.object(T,'suggest_filtered_guarded',side_effect=forged):
            x=t.call(w,ls,pin,qs,a.authority)
        self.assertEqual(x.status,'refused');self.assertEqual(x.reason,'shadow_advisory_contract_mismatch')
        self.assertIsNone(x.offer);self.assertEqual(x.features,())
    def test_mixed_import_context_foreign_class_rejected(self):
        # If package directory is also on sys.path, an actual top-level
        # counterpart exists but is NOT this package's exact result class.
        if not T.__package__:self.skipTest('mixed package context only')
        try:from frozen_voi_shadow import ShadowSuggestion as Foreign
        except ImportError:self.skipTest('isolated package has no top-level counterpart')
        self.assertIsNot(Foreign,ShadowSuggestion)
        t=_typed_tests.Typed('test_exact_current_switch_without_provider_outcome')
        w,p,ls,pin,qs,req,keys=t.make();a=t.issue(w,p,req,keys)
        real=T.suggest_filtered_guarded
        def foreign(*args,**kw):
            x=real(*args,**kw)
            return Foreign(*(getattr(x,f.name) for f in fields(ShadowSuggestion)))
        with patch.object(T,'suggest_filtered_guarded',side_effect=foreign):
            x=t.call(w,ls,pin,qs,a.authority)
        self.assertEqual(x.status,'refused');self.assertEqual(x.reason,'shadow_advisory_contract_mismatch')
        self.assertIsNone(x.offer)
if __name__=='__main__':unittest.main()
