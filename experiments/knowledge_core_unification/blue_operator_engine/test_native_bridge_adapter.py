import unittest
import numpy as np
from .native_bridge_adapter import NativePreparedBridgeAdapter,NativeDistributionGuard,NativeLifecycleRefused,NativeBridgeRefused
from .test_query_session import setup
from .engine import KnowledgeFrame
from .query_session import PreparedModelHandle

class NativeBridgeAdapterTests(unittest.TestCase):
    def make(self,enabled=True,cap=96):
        f,p,m=setup();a=NativePreparedBridgeAdapter(m,enabled=enabled,payload_cap=cap)
        pin=dict(owner=object(),physical_epoch=object(),onset=object(),query=b'q',frame=f,generation=m.generation)
        a.begin_query(**pin,tick=10);return f,p,m,a,pin
    def start(self,a,pin,pos,tick):return a.begin_distribution(**pin,position=pos,tick=tick)
    def read(self,a,p,pin,pos,tick,g):
        z=a.read_bridge(**pin,position=pos,tick=tick,g=g)
        self.assertEqual(z.values.tobytes(),p.read(pin['frame'],g,trace=False).values.tobytes());return z
    def end(self,a,pin,pos,tick,expected=True):
        return a.end_distribution(**pin,position=pos,tick_after=tick+4,physical_frame_ticks=list(range(tick+1,tick+5)),bridge_expected=expected)
    def test_exact_known_gaps_changing_masks_and_current_gate(self):
        f,p,m,a,pin=self.make()
        for pos,g in enumerate(([.5,.5,0],[.1,0,.9],[0,.2,.8])):
            tick=10+4*pos;self.assertTrue(self.start(a,pin,pos,tick));self.assertEqual(self.read(a,p,pin,pos,tick,g).path,'session');self.assertTrue(self.end(a,pin,pos,tick))
        self.assertEqual(a.stats()['page_hits'],3);self.assertEqual(a.stats()['page_misses'],3);self.assertEqual(a.cached_payload_bytes,96)
        a.end_query();self.assertEqual(a.cached_payload_bytes,0)
    def test_known_skip_acknowledged_without_rearm(self):
        f,p,m,a,pin=self.make();self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0]);self.end(a,pin,0,10)
        self.assertTrue(self.start(a,pin,1,14));self.assertTrue(self.end(a,pin,1,14,False))
        self.assertTrue(self.start(a,pin,2,18));z=self.read(a,p,pin,2,18,[1,0,0]);self.assertEqual(z.resolution.reused_pages,(0,));self.end(a,pin,2,18);a.end_query()
    def test_missing_expected_bridge_invalidates_and_no_rearm(self):
        f,p,m,a,pin=self.make();self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0]);self.end(a,pin,0,10)
        self.start(a,pin,1,14);self.assertFalse(self.end(a,pin,1,14,True));self.assertEqual(a.cached_payload_bytes,0)
        self.assertFalse(self.start(a,pin,2,18));self.assertEqual(self.read(a,p,pin,2,18,[1,0,0]).path,'reference')
        with self.assertRaises(NativeLifecycleRefused):a.begin_query(**pin,tick=20)
        a.end_query()
        with self.assertRaises(NativeLifecycleRefused):a.begin_query(**{**pin,'onset':object()},tick=30)
        fresh={**pin,'onset':object(),'physical_epoch':object()};a.begin_query(**fresh,tick=30);self.start(a,fresh,0,30);self.assertEqual(self.read(a,p,fresh,0,30,[1,0,0]).path,'session');self.end(a,fresh,0,30);a.end_query()
    def test_multiple_reads_outside_distribution_and_wrong_bridge_clock(self):
        for fault in ('multiple','outside','clock'):
            f,p,m,a,pin=self.make()
            if fault=='multiple':self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0]);z=self.read(a,p,pin,0,10,[1,0,0])
            elif fault=='outside':z=self.read(a,p,pin,0,10,[1,0,0])
            else:self.start(a,pin,0,10);z=self.read(a,p,pin,0,11,[1,0,0])
            self.assertEqual(z.path,'reference');self.assertEqual(a.cached_payload_bytes,0);self.assertFalse(a.guard.qualified);a.end_query()
    def test_position_clock_and_physical_frame_faults(self):
        for fault in ('skip_pos','clock_gap','frame_gap','unknown_frames','nested','wrong_end'):
            f,p,m,a,pin=self.make();self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0])
            if fault=='frame_gap':self.assertFalse(a.end_distribution(**pin,position=0,tick_after=14,physical_frame_ticks=[11,12,14,15],bridge_expected=True))
            elif fault=='unknown_frames':self.assertFalse(a.end_distribution(**pin,position=0,tick_after=14,physical_frame_ticks=None,bridge_expected=True))
            elif fault=='wrong_end':self.assertFalse(a.end_distribution(**pin,position=1,tick_after=14,physical_frame_ticks=[11,12,13,14],bridge_expected=True))
            elif fault=='nested':self.assertFalse(self.start(a,pin,1,14))
            else:
                self.end(a,pin,0,10)
                self.assertFalse(self.start(a,pin,2 if fault=='skip_pos'else 1,14 if fault=='skip_pos'else 15))
            self.assertEqual(a.cached_payload_bytes,0);self.assertFalse(a.guard.qualified);a.end_query()
    def test_rollback_training_unknown_history_and_source_change(self):
        for reason in ('rollback','training started','unknown physical history','source authority changed'):
            f,p,m,a,pin=self.make();self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0]);self.end(a,pin,0,10)
            a.invalidate(reason);self.assertFalse(self.start(a,pin,1,14));self.assertEqual(self.read(a,p,pin,1,14,[1,0,0]).path,'reference');self.assertEqual(a.cached_payload_bytes,0);a.end_query()
    def test_mismatch_and_model_rebind_refusal(self):
        for field in ('owner','physical_epoch','onset','query','frame'):
            f,p,m,a,pin=self.make();self.start(a,pin,0,10)
            changed={**pin,field:(b'different'if field=='query'else KnowledgeFrame(f.h+1)if field=='frame'else object())}
            z=self.read(a,p,changed,0,10,[1,0,0]);self.assertEqual(z.path,'reference');self.assertEqual(a.cached_payload_bytes,0);a.end_query()
        f,p,m,a,pin=self.make();self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0]);self.end(a,pin,0,10)
        new=m.revise(p,m.generation.serial+1);self.assertFalse(self.start(a,pin,1,14))
        with self.assertRaises(NativeBridgeRefused):a.read_bridge(**{**pin,'generation':new},position=1,tick=14,g=[1,0,0])
        self.assertEqual(a.cached_payload_bytes,0);a.end_query()
    def test_source_structure_mutation_and_observer_failure_close(self):
        f,p,m,a,pin=self.make();self.start(a,pin,0,10);self.read(a,p,pin,0,10,[1,0,0]);self.end(a,pin,0,10)
        p._compiled.clear()
        self.assertFalse(self.start(a,pin,1,14))
        with self.assertRaises(NativeBridgeRefused):a.read_bridge(**pin,position=1,tick=14,g=[1,0,0])
        self.assertEqual(a.cached_payload_bytes,0);a.end_query()
        f,p,m,a,pin=self.make();self.start(a,pin,0,10)
        def fail(_):raise RuntimeError('host observer failure')
        cb=a.callback(**{k:v for k,v in pin.items()if k!='frame'},position=0,tick=10,observe=fail)
        with self.assertRaises(RuntimeError):cb(f,[1,0,0])
        self.assertFalse(a.guard.qualified);self.assertEqual(a.cached_payload_bytes,0);a.end_query()
    def test_no_trusted_onset_reference_only_and_callback_reuse(self):
        f,p,m=setup();a=NativePreparedBridgeAdapter(m,enabled=True)
        pin=dict(owner=object(),physical_epoch=object(),onset=object(),query='q',frame=f,generation=m.generation)
        self.assertEqual(self.read(a,p,pin,0,10,[1,0,0]).path,'reference');self.assertEqual(a.cached_payload_bytes,0)
        a.begin_query(**pin,tick=10);self.start(a,pin,0,10);cb=a.callback(**{k:v for k,v in pin.items()if k!='frame'},position=0,tick=10);cb(f,[1,0,0]);self.end(a,pin,0,10)
        self.start(a,pin,1,14);self.assertEqual(cb(f,[1,0,0]).values.tobytes(),p.read(f,[1,0,0],trace=False).values.tobytes());self.assertFalse(a.guard.qualified);self.assertEqual(a.cached_payload_bytes,0);a.end_query()
    def test_default_disabled_exact_reference_and_bad_gate(self):
        f,p,m,a,pin=self.make(False);self.start(a,pin,0,10);self.assertEqual(self.read(a,p,pin,0,10,[1,0,0]).path,'reference');self.end(a,pin,0,10);self.assertEqual(a.cached_payload_bytes,0);a.end_query()
        f,p,m,a,pin=self.make();self.start(a,pin,0,10)
        with self.assertRaises(NativeBridgeRefused):a.read_bridge(**pin,position=0,tick=10,g=[1,1,0])
        self.assertEqual(a.cached_payload_bytes,0);a.end_query()
    def test_guard_callback_composition_and_no_second_numeric_cache(self):
        f,p,m=setup();reasons=[];guard=NativeDistributionGuard(reasons.append);pin=dict(owner=object(),physical_epoch=object(),onset=object(),query=b'q',frame=f,generation=m.generation)
        guard.begin_query(**pin,tick=10);guard.begin_distribution(**pin,position=0,tick=10);guard.note_bridge(**pin,position=0,tick=10)
        guard.invalidate('host rollback');self.assertEqual(reasons,['host rollback']);self.assertFalse(guard.qualified);guard.end_query();self.assertEqual(reasons[-1],'query ended')
    def test_real_kernel_selected_bridge_callback(self):
        from .native_operator_bank import OperatorKernel,KernelReader
        from ..blue_zone_activation.geometry import Geometry
        rng=np.random.default_rng(99);geo=Geometry(99);reader=KernelReader(OperatorKernel(geo,99),'hybrid',rng.normal(size=(8,64,3)),rng.normal(size=(65,8)))
        f=geo.frame(rng.normal(size=(3,64)),'factorized');m=PreparedModelHandle(reader.prepared,1);a=NativePreparedBridgeAdapter(m,enabled=True)
        pin=dict(owner=object(),physical_epoch=object(),onset=object(),query='q',frame=KnowledgeFrame(f.h),generation=m.generation)
        a.begin_query(**pin,tick=10)
        for pos,idx in enumerate((np.array([0,3,4]),np.array([0,4,5]),np.array([0,5,7]))):
            tick=10+4*pos;self.start(a,pin,pos,tick);g=np.array([.2,.3,.5]);seen=[]
            cb=a.callback(**{k:v for k,v in pin.items()if k!='frame'},position=pos,tick=tick,observe=seen.append)
            x=reader.read_selected(f,idx,g,bridge_read=cb);y=reader.read_selected(f,idx,g)
            self.assertEqual(x[0].tobytes(),y[0].tobytes());self.assertEqual(len(seen),1);self.end(a,pin,pos,tick)
        self.assertEqual(a.stats()['page_hits'],2);a.end_query();self.assertEqual(a.cached_payload_bytes,0)

if __name__=='__main__':unittest.main()
