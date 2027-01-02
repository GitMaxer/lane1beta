"""Independent exact separator support-key replay parity and fault injection."""
import os,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .test_observed_factorized import fanout_fixture,factor_truth
from .test_observed_conjunctive import raw_oracle
from . import observed_factorized as mod
from .observed_factorized import FactorizedIntent,FactorizedBudget,read_factorized_patterns

class TestSupportKeys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def read(self,w,i,mode='support_keys',cap=1000000,method='separator_adaptive'):
        return read_factorized_patterns(self.b,w,i,budget=cap,method=method,qualification=mode)
    def test_exact_parity_and_key_universe(self):
        for j,k in enumerate(('triangle','triangle_sparse','triangle_close_sparse','triangle_filtered','square','square_sparse','square_separator_sparse','square_skew','path3','path4')):
            w,p=fanout_fixture(self.c,115030+j,8,k)
            sep=('x1',) if k=='path3' else ('x1','x2') if k=='path4' else ('x0','x1') if len(p.variables)==3 else ('x0','x2')
            for strict in (False,True):
                p=replace(p,strict_singleton=strict);truth,slots=raw_oracle(w,p)
                selected=tuple(dict.fromkeys([x.subjects for x in truth[:2]]+[tuple(v.subjects[-1] for v in p.variables)]))
                for obj in ('count','blocks','all'):
                    i=FactorizedIntent(p,sep,obj!='count',selected if obj=='blocks' else (),obj=='all')
                    a=self.read(w,i);b=self.read(w,i,'full_cartesian')
                    self.assertTrue(a.count_independently_verified,(k,obj,a.reason))
                    self.assertEqual((a.pattern_count,a.blocks,a.selected,a.expanded_patterns,a.slots,a.current_edges),
                                     (b.pattern_count,b.blocks,b.selected,b.expanded_patterns,b.slots,b.current_edges))
                    self.assertEqual((a.pattern_count,a.slots),(len(truth),slots))
                    self.assertLessEqual(a.verified_separator_keys,a.separator_universe)
                    if len(sep)==2 and len(p.variables)==3:self.assertEqual(a.verification_mode,'direct_relation_support')
                    self.assertEqual(b.verified_separator_keys,b.separator_universe)
    def test_explicit_reversed_separator_order(self):
        for j,k in enumerate(('triangle','square','path4')):
            w,p=fanout_fixture(self.c,293031+j,8,k)
            sep=('x1','x0') if k=='triangle' else ('x2','x0') if k=='square' else ('x2','x1')
            truth,slots=raw_oracle(w,p);i=FactorizedIntent(p,sep,True,expand_all=True)
            a=self.read(w,i);b=self.read(w,i,'full_cartesian')
            self.assertTrue(a.count_independently_verified)
            self.assertEqual((a.pattern_count,a.blocks,a.expanded_patterns),(len(truth),factor_truth(p,sep,truth),truth))
            self.assertEqual((a.blocks,a.expanded_patterns),(b.blocks,b.expanded_patterns))
    def test_sparse_projection_and_budget(self):
        w,p=fanout_fixture(self.c,42231,32,'square_separator_sparse');i=FactorizedIntent(p,('x0','x2'),True)
        a=self.read(w,i,cap=10000000);b=self.read(w,i,'full_cartesian',10000000)
        self.assertTrue(a.count_independently_verified);self.assertEqual(a.pattern_count,b.pattern_count)
        self.assertEqual(a.verification_mode,'one_free_branch_support');self.assertLess(a.verified_separator_keys,a.separator_universe)
        for cap in (0,1,1000,10000,a.work_units-1,a.work_units):
            r=self.read(w,i,cap=cap);self.assertLessEqual(r.work_units,cap)
            if r.count_independently_verified:self.assertEqual(r.pattern_count,a.pattern_count)
            else:self.assertFalse(r.blocks or r.current_edges or r.selected or r.expanded_patterns)
    def test_adversarial_support_key_omission_duplicate_foreign(self):
        w,p=fanout_fixture(self.c,77130,8,'triangle');i=FactorizedIntent(p,('x0','x1'),True)
        original=mod._independent_support_keys
        for tamper in ('omit','duplicate','foreign','universe'):
            def bad(*a,**kw):
                keys,mode,universe=original(*a,**kw)
                if tamper=='omit':keys=keys[:-1]
                elif tamper=='duplicate':keys=keys+(keys[0],)
                elif tamper=='foreign':keys=keys+((keys[0][0],'foreign-subject'),)
                else:universe-=1
                return keys,mode,universe
            with patch.object(mod,'_independent_support_keys',bad):
                r=self.read(w,i);self.assertEqual(r.status,'refused');self.assertFalse(r.count_independently_verified)
        producer=mod._factor_producer
        def wrong(*a,**kw):
            n,b,keep=producer(*a,**kw);return n,b[:-1],keep
        with patch.object(mod,'_factor_producer',wrong):
            self.assertEqual(self.read(w,i).status,'refused')
    def test_stale_and_explicit_qualification(self):
        w,p=fanout_fixture(self.c,11371,8,'triangle_filtered');i=FactorizedIntent(p,('x0','x1'))
        with self.assertRaises(ValueError):self.read(w,i,'support_keys',method='enumerate_independent')
        x=w.revise(add=(self.c.Fact('later','foreign','s0-0','r0','s1-0','new-source'),))
        self.assertEqual(x.scope_versions[p.context],p.scope_version);self.assertEqual(self.read(x,i).status,'refused')
        self.assertEqual(self.read(w,replace(i,pattern=replace(p,scope_version='wrong'))).status,'refused')
        # Current actual external source-only revision must invalidate old
        # exact scope pin even if propositions/objects remain unchanged.
        f=next(f for f in w.facts if f.scope==p.context and f.role=='r0' and f.source=='g0')
        y=w.revise(retract=(f.key,),add=(replace(f,source='new-group'),))
        old=replace(i,pattern=replace(p,generation=y.version))
        self.assertEqual(self.read(y,old).status,'refused')
        current=replace(old,pattern=replace(old.pattern,scope_version=y.scope_versions[p.context]))
        a=self.read(y,current);b=self.read(y,current,'full_cartesian')
        self.assertTrue(a.count_independently_verified)
        self.assertEqual((a.pattern_count,a.slots),(b.pattern_count,b.slots))

if __name__=='__main__':unittest.main()
