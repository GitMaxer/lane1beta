"""Actual author fixture transfer focused regression tests."""
import os,unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
from .benchmark_u16_logical_reuse_transfer import *
from . import benchmark_u16_logical_reuse_transfer as m
@unittest.skipUnless(os.environ.get('GOA_U16_REFERENCE'),'exact authorized U16 reference required')
class U16ReuseTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core,tests,bench,worlds,cls.pins=load_reference(Path(os.environ['GOA_U16_REFERENCE']))
        cls.cases,_,_=collect(cls.core,tests,bench,worlds);cls.b=bind_hkb_read(cls.core.read)
    def test_literal_union_and_observed_unknown(self):
        for label,w,laws,scope,sub,ob,o in self.cases:
            if label not in ('scope:test_membership_is_open','scope:test_missing_path'):continue
            expected,conflicts=literal_flat(w,laws,scope,sub,laws[0].head)
            self.assertFalse(conflicts)
            if label.endswith('membership_is_open'):
                self.assertEqual(expected,('conditional_derived',(('дерево','observed'),('медь','conditional'))));self.assertEqual(o.values,('медь',))
            else:
                self.assertEqual(expected,('fact',(('дерево','observed'),)));self.assertEqual(o.status,'unknown')
    def test_underfunded_pin_actually_bounded(self):
        label,w,laws,scope,sub,ob,o=next(c for c in self.cases if c[0]=='benchmark:held')
        q=Query(sub,laws[0].head);expected,conflicts=literal_flat(w,laws,scope,sub,q.predicate);orig=m.caller_catalog_pin;caps=[]
        def checked(*a,**kw):
            caps.append(kw['budget'].max_work_units);return orig(*a,**kw)
        with patch.object(m,'caller_catalog_pin',side_effect=checked):
            r=arm(self.b,w,laws,scope,q,1,'public_reuse',expected,conflicts)
        self.assertEqual(caps,[1]);self.assertEqual(r['work'],1);self.assertEqual(r['status'],'pin_deferred');self.assertFalse(r['qualified'])
    def test_actual_complete_paired_certificate(self):
        for label in ('benchmark:held','scope:test_membership_is_open','scope:test_conflicting_head_and_premise','scope:test_missing_path'):
            _,w,laws,scope,sub,ob,o=next(c for c in self.cases if c[0]==label)
            q=Query(sub,laws[0].head);exp,conf=literal_flat(w,laws,scope,sub,q.predicate)
            a,b,c=(arm(self.b,w,laws,scope,q,1024,method,exp,conf) for method in METHODS)
            self.assertTrue(a['qualified'] and b['qualified'] and c['qualified']);compare_cert(a['_primary'],b['_primary']);compare_cert(a['_primary'],c['_primary'])
            self.assertEqual(a['work'],c['work']);self.assertEqual(a['work']-b['work'],1)
            with self.assertRaises(AssertionError):compare_cert(a['_primary'],replace(b['_primary'],proof=None))
if __name__=='__main__':unittest.main()
