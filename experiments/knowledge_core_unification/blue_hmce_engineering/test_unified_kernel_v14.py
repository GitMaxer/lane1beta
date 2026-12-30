"""V14 component integration through pinned Flat methods/fixture; no Flat owner."""
import asyncio,contextvars,dataclasses,json,threading,unittest
from pathlib import Path
import numpy as np
from test_native_read_v11 import Mini,Fixture,REPO,ASSETS,SEED,inventory
from unified_kernel_v14 import *
from packed_chronology_v14 import fit_packed_detached
from chronology_transition import Observation
class ChronMini(Mini):
    _decoder_query=staticmethod(__import__('ziwago.organism.flat',fromlist=['ZiwagoPureSynapticDialogueOrganismV14']).ZiwagoPureSynapticDialogueOrganismV14._decoder_query)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=Fixture(REPO,ASSETS/'data/gpt2',seed=SEED);cls.train,cls.rows=inventory()
        cls.special=cls.rows[0]['source'];cls.unknown=cls.rows[-2]['source']
    def build(self,policy,with_enrollment=True):
        k=Kernel(policy,seed=SEED)
        for s in (*self.train,self.special,self.unknown):k.register_v7(s)
        if with_enrollment:self.assertTrue(k.enroll_v7([s.source_id for s in self.train])['qualified'])
        return k
    def read(self,s,policy,core_cls=Mini):
        k=self.build(policy);core=core_cls(self.f)
        with k.owner_scope(core,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha)as o:
            o.preflight()
            def call(c):
                q=c.compute_stimulus_vec64(c.encode_text(s.prompt))
                return c._prepare_language_query(s.prompt,q)
            result,events,logs,e=o.fixture_read(s.source_id,call,lambda c:setattr(c.chemistry,'tick',0))
            self.assertFalse(e.actual);self.assertEqual(o.stamp().tick,0)
            self.assertFalse(o.qualify_credit());self.assertFalse(o.qualify_packed_chronology())
            occ=o.source_occurrence_receipts();z=next(x for x in occ if x['source']==s.source_id);self.assertEqual(z['source_sha'],s.digest)
            u=o.uncertainty_receipt(s.source_id);self.assertFalse(u['deterministic_authority']);self.assertIsNone(u['positive_probability_hypotheses'])
            with self.assertRaises((ValueError,RuntimeError)):o.train_native_one(s.source_id,(101,),wave=1)
        self.assertNotIn('_prepare_language_query',vars(core))
        self.assertTrue(k.verify_ledger(k.ledger_snapshot()))
        return result,events,logs,e,k
    def test_exact_default_and_sidecar_stock(self):
        a,e,logs,ev,_=self.read(self.special,Policy())
        self.assertEqual(logs,[]);self.assertEqual(ev.scope_status,'stock')
        b,g,_,bv,k=self.read(self.special,Policy(source='observe',sidecar=True,learning='residual'))
        self.assertTrue(__import__('torch').equal(a[0],b[0]));self.assertEqual(e,g)
        self.assertIsNotNone(bv.physical_sha)
        st=k.status();self.assertFalse(st['native_source_filter_qualified']);self.assertFalse(st['native_active_credit_qualified'])
        self.assertTrue(all(not v['enabled']for v in st['reserved'].values()))
    def test_preserve_and_unknown_stock_exact(self):
        s=self.special;a,e,logs,ev,k=self.read(s,Policy(source='preserve',sidecar=True))
        self.assertTrue(any(r['stage']=='v11_filter_plan'for r in logs))
        self.assertIsNotNone(ev.physical_sha)
        u=self.unknown;b,g,_,_,_=self.read(u,Policy())
        c,h0,_,_,_=self.read(u,Policy(source='preserve',learning='residual',sidecar=True))
        self.assertTrue(__import__('torch').equal(b[0],c[0]));self.assertEqual(g,h0)
        self.assertTrue(k.verify_ledger(k.ledger_snapshot()))
        t=k.ledger_snapshot();t['rows'][0]['output_authority']=True;self.assertFalse(k.verify_ledger(t))
    def test_source_revision_alias_and_no_duplicate_scope(self):
        k=self.build(Policy(source='preserve'));s=self.special;core=Mini(self.f)
        with self.assertRaises((ValueError,RuntimeError)):k.register_v7(dataclasses.replace(s,source_id='duplicate-other'))
        with self.assertRaises((ValueError,RuntimeError)):k.register_v7(dataclasses.replace(s,revision=2,raw=s.raw+b' '))
        k.register_v7(dataclasses.replace(s,revision=1,raw=s.raw+b' Extra.'))
        with k.owner_scope(core,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha)as o:
            o.preflight()
            def call(c):
                t=k.registry[s.source_id].v7
                return c._prepare_language_query(t.prompt,c.compute_stimulus_vec64(c.encode_text(t.prompt)))
            _,_,log,ev=o.fixture_read(s.source_id,call,lambda c:setattr(c.chemistry,'tick',0))
            self.assertEqual(log,[]);self.assertIn('revision',ev.scope_status)
        self.assertTrue(k.verify_ledger(k.ledger_snapshot()))
    def test_failed_cap_restore_no_observation(self):
        k=self.build(Policy(source='observe'));c=Mini(self.f)
        with k.owner_scope(c,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha)as o:
            o.preflight()
            def bad(x):
                x.chemistry.tick+=1;raise ValueError('fixture corrupt callback')
            with self.assertRaises(ValueError):o.fixture_read(self.special.source_id,bad,lambda c:setattr(c.chemistry,'tick',0))
            self.assertEqual(o.stamp().tick,0);self.assertNotIn('_prepare_language_query',vars(c))
        rows=k.ledger_snapshot()['rows'];self.assertFalse(any(r['stage']=='native_source_receipt'for r in rows));self.assertTrue(any(r['stage']=='fixture_source_refused'for r in rows))
    def test_opening_reentry_fixed_config_foreign_thread_and_stale(self):
        k=self.build(Policy(source='observe'));c=Mini(self.f);reentry=[]
        def digest(x):
            try:
                with k.owner_scope(c,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha):pass
            except (ValueError,RuntimeError):reentry.append(True)
            return x.digest()
        with k.owner_scope(c,fixture_digest=digest,fixture_provider=self.f.provider_sha)as o:
            o.preflight();self.assertTrue(reentry)
            with self.assertRaises(AttributeError):k.policy=Policy(source='preserve')
            with self.assertRaises(TypeError):k.registry['evil']=None
            with self.assertRaises(AttributeError):o.core=Mini(self.f)
            with self.assertRaises((ValueError,RuntimeError)):k.enroll_v7(k.enrollment)
            foreign=[]
            def run():
                try:o.stamp()
                except (ValueError,RuntimeError):foreign.append(True)
                try:k.register_v7(self.special)
                except (ValueError,RuntimeError):foreign.append(True)
            th=threading.Thread(target=run);th.start();th.join()
            self.assertEqual(len(foreign),2)
        with self.assertRaises((ValueError,RuntimeError)):o.stamp()
        with self.assertRaises((ValueError,RuntimeError)):
            with k.owner_scope(Mini(self.f),fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha):pass
    def test_async_foreign_and_stale_copied_context(self):
        k=self.build(Policy());core=Mini(self.f)
        async def main():
            with k.owner_scope(core,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha)as lease:
                lease.preflight();copied=contextvars.copy_context()
                async def foreign():
                    with self.assertRaises((ValueError,RuntimeError)):lease.stamp()
                    with self.assertRaises((ValueError,RuntimeError)):k.register_v7(self.special)
                await asyncio.create_task(foreign(),context=copied)
            async def stale():
                with self.assertRaises((ValueError,RuntimeError)):lease.stamp()
            await asyncio.create_task(stale(),context=copied)
        asyncio.run(main())
    def test_chronology_exclusive_observer_refuses_unqualified(self):
        k=self.build(Policy(source='preserve',chronology='packed_detached'))
        p=json.loads((HERE.parent/'blue_hmce_research/R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text())['rows'][0]
        k.register_chronology(p);c=ChronMini(self.f)
        with k.owner_scope(c,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha)as o:
            o.preflight()
            def call(x):
                q,poles,_=x._prepare_language_query(p['raw'],x.compute_stimulus_vec64(x.encode_text(p['raw'])))
                return x._decoder_query(q,poles)
            z,e,log,ev=o.fixture_read(p['source_id'],call,lambda c:setattr(c.chemistry,'tick',0))
            self.assertEqual(ev.scope_status,'chronology_observe')
            self.assertFalse(any(x.get('stage','').startswith('v11')for x in log))
            self.assertTrue(any(x.get('stage')=='chronology_refused'for x in log))
            self.assertFalse(o.qualify_packed_chronology());self.assertIsNone(o.packed_latent_diagnostic(p['source_id']))
    def test_detached_transition_independent_gate_and_exact_component(self):
        m,r=fit_packed_detached([]);self.assertIsNone(m);self.assertFalse(r['native_authority'])
        z=np.eye(64);o=Observation('fixture','1'*64,2,'heldout','Dawn',('A','B'),(0,1),z[0],z[1],'2'*64,'3'*64)
        m,r=fit_packed_detached([o]);self.assertIsNone(m);self.assertIn('held',r['refusal'])
        # Detached fixture observations, no native efficacy. Both literal order
        # variants in two independent groups per split, exact reverse vectors.
        rng=np.random.default_rng(4113);obs=[]
        for split,offset in [('fit',0),('cal',10)]:
            for i,ctx in enumerate(('Dawn','Night')):
                a,b=rng.normal(size=(2,64)).astype(np.float32);g=offset+i
                for j,(x,y)in enumerate(((a,b),(b,a))):
                    obs.append(Observation(f'{split}{g}{j}',sha(f'{split}{g}{j}'.encode()),g,split,ctx,('A','B')if j==0 else('B','A'),(2*g,2*g+1)if j==0 else(2*g+1,2*g),x,y,'2'*64,'3'*64))
        m,r=fit_packed_detached(obs,seed=SEED)
        self.assertFalse(r['native_authority']);self.assertGreater(len(r['receipts']),0)
        if m is not None:self.assertTrue(r['qualified'])
    def test_conflicting_physical_source_and_duplicate_cross_split_refusal(self):
        z=np.eye(64,dtype=np.float32);obs=[]
        def pair(split,g,context,a,b):
            for j,(x,y)in enumerate(((a,b),(b,a))):
                obs.append(Observation(f'{split}{g}{j}',sha(f'{split}{g}{j}'.encode()),g,split,context,('A','B')if j==0 else('B','A'),(2*g,2*g+1)if j==0 else(2*g+1,2*g),x,y,'2'*64,'3'*64))
        pair('fit',1,'Dawn',z[0],z[1]);pair('fit',2,'Night',z[2],z[3])
        pair('cal',11,'Dawn',z[0],z[5]);pair('cal',12,'Night',z[6],z[7])
        m,r=fit_packed_detached(obs);self.assertIsNone(m);self.assertIn('contradictory',r['refusal']);self.assertFalse(r['native_authority'])
        obs=obs[:4];pair('cal',11,'Dawn',z[0],z[1]);pair('cal',12,'Night',z[6],z[7])
        m,r=fit_packed_detached(obs);self.assertIsNone(m);self.assertIn('identical physical',r['refusal'])
    def test_ledger_budget_refuses_before_hook(self):
        k=Kernel(Policy(source='stock',max_records=12,max_ledger_bytes=12000));k.register_v7(self.special);c=Mini(self.f)
        with k.owner_scope(c,fixture_digest=lambda c:c.digest(),fixture_provider=self.f.provider_sha)as o:
            o.preflight();called=[]
            with self.assertRaises((ValueError,RuntimeError)):o.fixture_read(self.special.source_id,lambda x:called.append(1),lambda c:setattr(c.chemistry,'tick',0))
            self.assertFalse(called);self.assertEqual(o.stamp().tick,0)
if __name__=='__main__':unittest.main()
