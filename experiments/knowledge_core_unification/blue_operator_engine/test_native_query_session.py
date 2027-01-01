import unittest
import numpy as np
from types import SimpleNamespace
from .engine import KnowledgeFrame
from .prepared import PreparedResonator
from .test_query_session import setup
from .native_query_session import FixedQueryProvider

class NativeQuerySessionTests(unittest.TestCase):
    def make(self):
        f,p,m=setup();core=SimpleNamespace(chemistry=SimpleNamespace(tick=10))
        reader=SimpleNamespace(prepared=p,nbytes=100)
        provider=FixedQueryProvider(core,reader);provider.enable_frozen_model()
        return f,p,core,provider
    def test_exact_cache_lifecycle(self):
        f,p,c,z=self.make();z.begin_case('q',f.identity,True);z.start_query()
        z.enter_distribution(0);a=z._bridge(f,[1,0,0]);z.exit_distribution()
        c.chemistry.tick=14;z.enter_distribution(1);b=z._bridge(f,[1,0,0]);z.exit_distribution()
        np.testing.assert_array_equal(a.values,b.values)
        self.assertEqual(z.cache_events[-1]['page_hits'],1)
        z.on_restore('load_language_dynamic_state')
        q=z.end_case();self.assertTrue(q['cache_closed'])
        self.assertEqual(len(q['load_events']),1)
    def test_initial_constructor_structure_staleness_falls_back(self):
        f,p,c,z=self.make();z.begin_case('q',f.identity,True);z.start_query()
        p._pages=tuple(list(p._pages));z.enter_distribution(0)
        a=z._bridge(f,[1,0,0]);z.exit_distribution()
        np.testing.assert_array_equal(a.values,p.read(f,[1,0,0],trace=False).values)
        self.assertEqual(z.cache_events[-1]['status'],'refused')
        self.assertTrue(z.unknown_after_read)
    def test_refuses_unknown_generation_after_rollback(self):
        f,p,c,z=self.make();z.begin_case('q',f.identity,True);z.start_query()
        z.enter_distribution(0);z._bridge(f,[1,0,0]);z.exit_distribution()
        z.on_restore('load_language_branch_state')
        c.chemistry.tick=14;z.enter_distribution(1);b=z._bridge(f,[1,0,0]);z.exit_distribution()
        self.assertEqual(z.cache_events[-1]['status'],'refused')
        np.testing.assert_array_equal(b.values,p.read(f,[1,0,0],trace=False).values)
        z.end_case()
    def test_source_mismatch_falls_back(self):
        f,p,c,z=self.make();z.begin_case('q',f.identity,True);z.start_query()
        g=KnowledgeFrame(f.h+1);z.enter_distribution(0);r=z._bridge(g,[1,0,0]);z.exit_distribution()
        self.assertEqual(z.cache_events[-1]['status'],'refused')
        np.testing.assert_array_equal(r.values,p.read(g,[1,0,0],trace=False).values)
    def test_missing_onset_refused(self):
        f,p,c,z=self.make();z.begin_case('q',f.identity,True)
        z.enter_distribution(0);z._bridge(f,[1,0,0]);z.exit_distribution()
        self.assertEqual(z.cache_events[-1]['reason'],'query lifecycle not qualified')

    def test_module_global_import_regression(self):
        import symtable,builtins
        from pathlib import Path
        from . import native_query_session as module
        p=Path(module.__file__)
        table=symtable.symtable(p.read_text(),str(p),'exec')
        known={x.get_name() for x in table.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}|set(dir(builtins))|{'__file__','__name__'}
        missing=[]
        def walk(t):
            for x in t.get_symbols():
                if x.is_referenced() and x.is_global() and x.get_name() not in known:missing.append((t.get_name(),x.get_name()))
            for c in t.get_children():walk(c)
        walk(table)
        self.assertEqual(missing,[])
    def test_provider_read_metadata_import(self):
        from .engine import Cost
        core=SimpleNamespace(chemistry=SimpleNamespace(tick=1))
        class Fake:
            nbytes=1
            def __init__(self):self.gate=self
            def route(self,*a,**kw):return np.array([3,5,7]),np.array([.5,.25,.25])
            def read_selected(self,*a,**kw):return np.zeros((8,3)),a[1],a[2],Cost(products=7)
        z=FixedQueryProvider(core,Fake())
        y,meta=z.read(None,1.,0.,0)
        self.assertEqual(meta['operator_cost']['products'],7)
        self.assertEqual(y.shape,(8,3))

    def test_optional_bridge_callback_exact_kernel_path(self):
        from .native_operator_bank import OperatorKernel,KernelReader
        from ..blue_zone_activation.geometry import Geometry
        from .query_session import PreparedModelHandle,PreparedSession
        rng=np.random.default_rng(99)
        geo=Geometry(99);kernel=OperatorKernel(geo,99)
        r=KernelReader(kernel,'hybrid',rng.normal(size=(8,64,3)),rng.normal(size=(65,8)))
        frame=geo.frame(rng.normal(size=(3,64)),'factorized')
        idx=np.array([3,5,7]);g=np.array([.2,.3,.5])
        ref=r.read_selected(frame,idx,g)
        same=r.read_selected(frame,idx,g,bridge_read=lambda f,z:r.prepared.read(f,z,trace=False))
        np.testing.assert_array_equal(ref[0],same[0])
        m=PreparedModelHandle(r.prepared,1);o=object();e=object()
        f=KnowledgeFrame(frame.h);s=PreparedSession(m,o,e,b'q',f,10,max_payload_bytes=96,cache_nodes=False)
        for t in (10,11):
            a=r.read_selected(frame,idx,g,bridge_read=lambda f,z:s.read(o,e,b'q',f,z,t,m.generation))
            self.assertEqual(ref[0].tobytes(),a[0].tobytes())
        self.assertLess(a[3].memory_macs,ref[3].memory_macs)
        with self.assertRaises(ValueError):r.read_selected(frame,idx,g,prepared=False,bridge_read=lambda f,z:None)

if __name__=='__main__':unittest.main()
