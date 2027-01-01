import unittest
import numpy as np
from .engine import KnowledgeFrame,OperatorBank,Program,Phase,Bind,ZonePage
from .prepared import PreparedResonator
from .query_session import PreparedModelHandle,PreparedSession,StaleSession
from .test_engine import fixture

def setup():
    f,b,r=fixture()
    p=Program('pair',(Phase('object','u','a'),Bind('u','relation','v','or','direct')),'v')
    t=Program('triple',(Phase('object','u','a'),Bind('u','relation','v','or','direct'),Bind('v','context','z','orc','dense')),'z')
    pages=(ZonePage(p,r.normal(size=(32,4)),True,r.permutation(32)),
           ZonePage(t,r.normal(size=(64,4))),ZonePage(t,r.normal(size=(64,4))))
    prep=PreparedResonator(b,f,pages);m=PreparedModelHandle(prep,7)
    return f,prep,m

class QuerySessionTests(unittest.TestCase):
    def make(self,cap=1024,cache_nodes=True):
        f,p,m=setup();owner=object();epoch=object()
        s=PreparedSession(m,owner,epoch,b'query',f,10,max_payload_bytes=cap,cache_nodes=cache_nodes)
        return f,p,m,owner,epoch,s
    def test_exact_gate_change_and_reuse(self):
        f,p,m,o,e,s=self.make()
        gates=([.5,.5,0],[.1,0,.9],[0,.2,.8],[.8,.1,.1],[0,0,1.])
        for i,g in enumerate(gates):
            x=s.read(o,e,b'query',f,g,10+i,m.generation)
            y=p.read(f,g,trace=False)
            np.testing.assert_array_equal(x.values,y.values)
            self.assertEqual(x.values.tobytes(),y.values.tobytes())
            self.assertLessEqual(x.cached_payload_bytes,1024)
            self.assertEqual(x.costs.weight_muls,len(x.selected)*4)
            if i>=2:self.assertEqual(x.costs.memory_macs,0)
        self.assertEqual(x.evaluated_nodes,())
        self.assertEqual(x.reused_pages,(2,))
        with self.assertRaises(ValueError):x.values.setflags(write=True)
    def test_nodes_reused_for_new_page(self):
        f,p,m,o,e,s=self.make()
        a=s.read(o,e,b'query',f,[0,1,0],10,m.generation)
        b=s.read(o,e,b'query',f,[0,0,1],11,m.generation)
        np.testing.assert_array_equal(b.values,p.read(f,[0,0,1],trace=False).values)
        self.assertEqual(b.evaluated_nodes,())
        self.assertEqual(b.costs.memory_macs,64*4)
        self.assertTrue(b.reused_nodes)
        self.assertLess(b.costs.products,a.costs.products)
    def test_bounded_lru_and_zero_cache(self):
        for cap in (0,32,64,256):
            f,p,m,o,e,s=self.make(cap)
            evict=0
            for i,g in enumerate(([1,0,0],[0,1,0],[0,0,1],[1,0,0],[.2,.3,.5])):
                x=s.read(o,e,b'query',f,g,10+i,m.generation)
                np.testing.assert_array_equal(x.values,p.read(f,g,trace=False).values)
                self.assertLessEqual(x.cached_payload_bytes,cap)
                evict+=x.evictions
                if cap==0:self.assertEqual(x.cache_entries,0)
            if cap==32:self.assertGreater(evict,0)
    def test_revision_and_source_mismatch_abort(self):
        for which in ('owner','epoch','query','frame','repeat','gap','model','structure'):
            f,p,m,o,e,s=self.make()
            s.read(o,e,b'query',f,[1,0,0],10,m.generation)
            args=[o,e,b'query',f,[1,0,0],11,m.generation]
            if which=='owner':args[0]=object()
            if which=='epoch':args[1]=object()
            if which=='query':args[2]=b'changed'
            if which=='frame':args[3]=KnowledgeFrame(f.h+1)
            if which=='repeat':args[5]=10
            if which=='gap':args[5]=12
            if which=='model':args[6]=m.revise(p,8)
            if which=='structure':p._compiled.clear()
            with self.assertRaises(StaleSession):s.read(*args)
            self.assertTrue(s.closed);self.assertEqual(s.cached_payload_bytes,0)
    def test_invalid_gate_no_advance(self):
        f,p,m,o,e,s=self.make()
        with self.assertRaises(ValueError):s.read(o,e,b'query',f,[1,1,0],10,m.generation)
        z=s.read(o,e,b'query',f,[1,0,0],10,m.generation)
        self.assertEqual(z.tick,10)
    def test_trace_and_fingerprint(self):
        f,p,m,o,e,s=self.make()
        a=s.read(o,e,b'query',f,[0,1,0],10,m.generation,trace=True)
        b=p.read(f,[0,1,0],trace=True)
        np.testing.assert_array_equal(a.values,b.values)
        self.assertTrue(a.node_digests)
        # Second fresh handle same exact model content, independently named
        # generation serial; identity still prevents cross-model reuse.
        new=PreparedModelHandle(p,8)
        self.assertEqual(new.generation.content_digest,m.generation.content_digest)

    def test_multi_and_chart_unitary_generation(self):
        from .engine import MultiBind,Join,ChartPath,Unitary
        from .tensor_sketch import TensorProductSketch
        from .local_unitary import LocalUnitary,givens
        from .latent_chart import LatentChart
        rng=np.random.default_rng(77)
        f=KnowledgeFrame(rng.normal(size=64))
        groups=tuple((i,i+1) for i in range(0,32,2))
        u=LocalUnitary(groups,tuple(givens(.3,.4) for _ in groups))
        basis=np.linalg.qr(rng.normal(size=(32,32))+1j*rng.normal(size=(32,32)))[0]
        chart=LatentChart(basis,('a',),(u,))
        bank=OperatorBank({}, {},multi={'m':TensorProductSketch((24,24,16),64,7)},
                          unitaries={'u':u},charts={'c':chart})
        pp=(Program('multi',(MultiBind(f.names,'out','m','event'),),'out'),
            Program('unitary',(Join(f.names,'h'),Unitary('h','out','u')),'out'),
            Program('chart',(Join(f.names,'h'),ChartPath('h','out','c',('a',),mode='fused')),'out'))
        p=PreparedResonator(bank,f,tuple(ZonePage(x,rng.normal(size=(64,3)))for x in pp))
        m=PreparedModelHandle(p,1);o=object();e=object();s=PreparedSession(m,o,e,b'q',f,1,max_payload_bytes=4096)
        for t,g in enumerate(([.3,.3,.4],[0,.7,.3],[1,0,0]),1):
            a=s.read(o,e,b'q',f,g,t,m.generation)
            np.testing.assert_array_equal(a.values,p.read(f,g,trace=False).values)
        self.assertEqual(a.costs.memory_macs,0)
    def test_explicit_known_gap_guard(self):
        f,p,m=setup();o=object();e=object()
        s=PreparedSession(m,o,e,b'q',f,1,require_consecutive=False)
        s.read(o,e,b'q',f,[1,0,0],1,m.generation)
        self.assertEqual(s.read(o,e,b'q',f,[1,0,0],5,m.generation).costs.memory_macs,0)
        with self.assertRaises(StaleSession):s.read(o,object(),b'q',f,[1,0,0],7,m.generation)
        with self.assertRaises(ValueError):m.revise(p,7)

if __name__=='__main__':unittest.main()
