"""Actual tiny MoE/SLL physical event, plus owner/call-site refusal tests."""
import asyncio,threading,unittest,torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_update_projector
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.organism.trainer_handoff import data_sha256
from bound import BoundScope
def fixture():
    torch.manual_seed(19)
    moe=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=8,seed=19,collect_telemetry=True)
    for c in moe.columns:
        c.pyr.cfg.stochastic=False;c.pyr.cfg.c_m=.1
        c.dendrite.w_syn.zero_();c.dendrite.alpha.zero_();c.w_ff.w_slow.zero_();c.w_ff.w_fast.zero_();c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False
        for k in range(4):c.w_ff.w_slow[8*k:8*(k+1),k]=5.
        c.w_rec.w_slow.zero_();c.w_fb.w_slow.zero_()
    l=SpikingLanguageLoop(moe,seed=20,learning_rate=.1);l.ensure_tokens([0,1,2]);return moe,l
def event(m):
    o=m.step(torch.eye(8)[0],learn=False);o.language_onset=True
    assert len(o.zone_event_frames)==1 and bool(o.combined_spikes.sum()>0)
    return o
class Credit:
    def __init__(self,l):self.loop=l;self.records=[]
    def call(self,W,x,e,gain,**kw):
        z=_update_projector(W,x,e,gain,**kw);self.records.append(z);return z
def callback(s,l):return s.update(l.w_projector,torch.ones(l.d_features),torch.ones(3),l.learning_rate,optimizer="sgd",weight_decay=0.)
class Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_actual_single_physical_tick_exact_stock(self):
    results=[]
    for bound in (False,True):
        m,l=fixture();c=Credit(l)
        if bound:
            with BoundScope(l,c)as s:
                self.assertIs(SpikingLanguageLoop._learn_token.__globals__["_update_projector"],_update_projector)
                o=event(m)
                with s.teacher(o,0,0,"actual-tiny",1.):r=l.learn(o,0,[0,1,2],1.);s.result(r)
            self.assertEqual(len(c.records),1);self.assertNotIn("_learn_token",vars(l))
        else:o=event(m);r=l.learn(o,0,[0,1,2],1.)
        self.assertEqual(r["loss_status"],"scored");results.append((data_sha256(l.export_state_dict()),data_sha256(m.export_state_dict())))
    self.assertEqual(*results)
 def test_direct_and_foreign_thread(self):
    m,l=fixture();c=Credit(l);s=BoundScope(l,c);W=l.w_projector.clone()
    with s:
        with self.assertRaises(RuntimeError):callback(s,l)
        o=event(m)
        with s.teacher(o,0,0,"actual",1.):
            with self.assertRaises(RuntimeError):callback(s,l)
            err=[]
            def foreign():
                try:callback(s,l)
                except RuntimeError as e:err.append(str(e))
            t=threading.Thread(target=foreign);t.start();t.join()
            self.assertEqual(len(err),1);self.assertTrue(torch.equal(W,l.w_projector))
            r=l.learn(o,0,[0,1,2],1.);s.result(r)
    with self.assertRaises(RuntimeError):callback(s,l)
    with self.assertRaises(RuntimeError):
        with s:pass
 def test_direct_after_actual_encoder_receipt(self):
    test=self
    class Probe(BoundScope):
        def observed(self,*a,**kw):
            super().observed(*a,**kw)
            W=self.loop.w_projector.clone()
            with test.assertRaisesRegex(RuntimeError,"call site"):callback(self,self.loop)
            test.assertTrue(torch.equal(W,self.loop.w_projector))
    m,l=fixture();c=Credit(l)
    with Probe(l,c)as s:
        o=event(m)
        with s.teacher(o,0,0,"actual",1.):r=l.learn(o,0,[0,1,2],1.);s.result(r)
    self.assertEqual(len(c.records),1)
 def test_foreign_task(self):
    async def work():
        m,l=fixture();c=Credit(l);W=l.w_projector.clone()
        with BoundScope(l,c)as s:
            o=event(m)
            with s.teacher(o,0,0,"actual",1.):
                async def foreign():
                    with self.assertRaisesRegex(RuntimeError,"foreign"):callback(s,l)
                await asyncio.create_task(foreign());self.assertTrue(torch.equal(W,l.w_projector))
                r=l.learn(o,0,[0,1,2],1.);s.result(r)
    asyncio.run(work())
 def test_atomic_install_failure(self):
    class Fail(BoundScope):
        def _validate_binding(self):raise RuntimeError("injected")
    m,l=fixture();s=Fail(l,Credit(l));W=l.w_projector.clone()
    with self.assertRaisesRegex(RuntimeError,"injected"):
        with s:pass
    self.assertFalse(s.active);self.assertNotIn("_learn_token",vars(l));self.assertTrue(torch.equal(W,l.w_projector))
 def test_unsupported_optimizer(self):
    m,l=fixture();l.projector_optimizer="rmsprop"
    with self.assertRaises(RuntimeError):
        with BoundScope(l,Credit(l)):pass
    self.assertNotIn("_learn_token",vars(l))
if __name__=="__main__":unittest.main()
