"""Pinned native CA3 methods and GPT-2 BPE source fixture only; no Flat owner."""
import dataclasses,types,unittest,threading
from test_native_read_v11 import Mini,Fixture,REPO,ASSETS
from source_admission_v15 import *
from g12_source_panel import inventory,category,key
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def basis(i):
    z=torch.zeros(64,dtype=torch.float32);z[i]=1;return z
class Bank:
    def __init__(self,qs):
        self.w_ca3_attractors=torch.stack(qs)if qs else torch.empty((0,64));self.w_ca3_sdr=torch.zeros((len(qs),2048));self.w_ca3_salience=torch.ones(len(qs));self.sdr_column_usage=torch.ones(2048)
    def _compute_cortical_sdr2048(self,ids,normalize=True):return ReadoutMath.compute_cortical_sdr2048(ids,normalize)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=Fixture(REPO,ASSETS/'data/gpt2');cls.ss=inventory('A')+inventory('B');cls.reg=Registry(cls.ss)
        cls.s=cls.ss[0];cls.foreign=next(x for x in cls.ss if key(x)!=key(cls.s)and x.split=='train');cls.unknown=next(x for x in cls.ss if category(x)=='unknown_ref');cls.novel=next(x for x in cls.ss if category(x)=='new_partner')
    def core(self,qs):
        c=Mini(self.f);c.dendritic_plateau_readout=Bank(qs);return c
    def probe(self,arm,s=None,rows=None,qs=None,q=None,full=False,training=True):
        s=s or self.s;rows=rows if rows is not None else [{key(self.foreign)}];qs=qs if qs is not None else [basis(0)];q=q if q is not None else .9*basis(0)+(.19**.5)*basis(1)
        c=self.core(qs);ct=Contract(self.reg,Policy(arm),fixture=True);w=witness(c,s)
        stock=w.bpe.token_ids if full else c.clause_content_ids(list(w.bpe.token_ids))
        with ct.scope(c,s,rows,training=training)as t:
            ids=t.plan_filter(stock);t.delivered(ids,ids,q);out,row=t.cleanup();t.prepared(out,row)
            return c,t,out,row
    def test_exact_stock_and_unknown(self):
        q=.9*basis(0)+(.19**.5)*basis(1)
        for s in (self.s,self.unknown,self.novel):
            c,t,out,row=self.probe('stock',s=s,q=q,training=False)
            b=self.core([basis(0)]);z,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(b.dendritic_plateau_readout,q)
            self.assertTrue(torch.equal(z,out));self.assertEqual(row,b.dendritic_plateau_readout.last_top_pole_idx)
            if s is not self.s:
                c,t,out,row=self.probe('composed',s=s,q=q,training=False)
                self.assertTrue(torch.equal(z,out));self.assertFalse(t.source_admitted);self.assertEqual(t.plan['stock'],t.plan['ids']);self.assertEqual(t.log[2]['actual_q_sha'],tsha(q))
    def test_arms_no_foreign_fallback_and_equal_dose(self):
        results={}
        for arm in ARMS:
            c,t,out,row=self.probe(arm,full=True)
            results[arm]=(t,out,row)
        for arm in ('keyed','cue','composed','composed_cue_sham','composed_deranged'):
            t,out,row=results[arm];self.assertIsNone(row);self.assertFalse(t.ro.last_top_pole_idx>=0)
            self.assertEqual(next(x for x in t.log if x['stage']=='cleanup')['eligible'],[])
        self.assertEqual(results['stock'][2],0);self.assertEqual(results['preserve'][2],0)
        # True and deranged cue have identical norm/angle, not identical direction.
        a=results['composed'][0];b=results['composed_deranged'][0]
        l=next(x for x in a.log if x['stage']=='precleanup_cue');r=next(x for x in b.log if x['stage']=='precleanup_cue')
        self.assertAlmostEqual(l['angle'],r['angle'],places=6);self.assertAlmostEqual(l['after_norm'],r['after_norm'],places=6);self.assertNotEqual(l['actual_sha'],r['actual_sha'])
        self.assertEqual(a.plan,b.plan);self.assertNotEqual(a.route,b.route)
        h=results['composed_cue_sham'][0];self.assertEqual(a.route,h.route);self.assertEqual(a.plan,h.plan)
        self.assertEqual(next(x for x in h.log if x['stage']=='precleanup_cue')['actual_sha'],r['actual_sha'])
    def test_real_filter_refusal_and_composition(self):
        _,keyed,_,row=self.probe('keyed');_,cue,_,_=self.probe('cue');_,p,_,_=self.probe('preserve');_,c,_,_=self.probe('composed');_,sh,_,_=self.probe('composed_deranged')
        self.assertFalse(keyed.plan['complete']);self.assertEqual(cue.status,'cue_refused_missing_physical_occurrences');self.assertFalse(cue.source_admitted)
        self.assertTrue(p.plan['complete']);self.assertTrue(c.plan['complete']);self.assertEqual(c.plan,sh.plan)
        self.assertGreater(len(c.plan['ids']),len(keyed.plan['ids']));self.assertIsNone(row)
        self.assertEqual(p.plan['ids'],c.plan['ids']);self.assertAlmostEqual(next(x for x in c.log if x['stage']=='precleanup_cue')['angle'],ANGLE,places=6)
    def test_same_route_positive_distinct_and_global_threshold_conflict(self):
        q=.9*basis(0)+(.19**.5)*basis(1)
        _,t,out,row=self.probe('preserve',rows=[{key(self.s)}],q=q,full=True)
        self.assertIsNone(row);self.assertTrue(torch.equal(out,torch.nn.functional.normalize(q,dim=0)));self.assertTrue(any(x['stage']=='g12_same_route_distinct_new_input'for x in t.log))
        # Keyed composed cue same source positive but global foreign close. Set bank
        # row foreign close to exact pre-cleanup transported q; must refuse admit.
        cue,_=transport(q,key(self.s));_,t,out,row=self.probe('composed',rows=[{key(self.s)},{key(self.foreign)}],qs=[basis(0),torch.nn.functional.normalize(cue,dim=0)],q=q,full=True)
        r=next(x for x in t.log if x['stage']=='cleanup');self.assertGreaterEqual(r['global_max'],MERGE);self.assertLess(r['eligible_max'],MERGE);self.assertEqual(row,0)
        self.assertTrue(any(x.get('reason')=='eligible_or_global_native_merge'for x in t.log))
    def test_live_writer_same_source_and_stale_refusal(self):
        c=self.core([]);ct=Contract(self.reg,Policy('composed'),fixture=True);s=self.s;w=witness(c,s)
        with ct.scope(c,s,[],training=True)as t:
            ids=t.plan_filter(c.clause_content_ids(list(w.bpe.token_ids)));q=basis(3);t.delivered(ids,ids,q);out,row=t.cleanup();t.prepared(out,row)
            # Native response IDs pass directly to pinned actual writer, not geometry.
            with self.assertRaises((ValueError,RuntimeError)):t.fixture_native_writer(self.foreign,out,list(ids),[1001],1.)
            z=t.fixture_native_writer(s,out,list(ids),[1001],1.);self.assertEqual(z['row'],0);self.assertFalse(z['output_authority'])
        with self.assertRaises((ValueError,RuntimeError)):t.fixture_native_writer(s,out,list(ids),[1001],1.)
    def test_fixture_actual_filter_stimulus_sdr_and_writer(self):
        c=self.core([basis(0)]);ct=Contract(self.reg,Policy('composed'),fixture=True);s=self.s;w=witness(c,s)
        old=c.dendritic_plateau_readout.w_ca3_attractors.clone()
        with ct.scope(c,s,[{key(self.foreign)}],training=True)as t:
            ids=t.plan_filter(c.clause_content_ids(list(w.bpe.token_ids)))
            q=c.compute_stimulus_vec64(list(ids));sdr=c.dendritic_plateau_readout._compute_cortical_sdr2048(list(ids))
            t.delivered(ids,ids,q,sdr);out,row=t.cleanup();t.prepared(out,row);self.assertIsNone(row)
            r=t.fixture_native_writer(s,out,list(ids),[1001],1.);self.assertEqual(r['row'],1);self.assertTrue(torch.equal(old,c.dendritic_plateau_readout.w_ca3_attractors[:1]))
            self.assertEqual(next(x for x in t.log if x['stage']=='physical_retained_fixture')['sdr_sha'],tsha(sdr))
    def test_occurrence_and_lease_refusals(self):
        c=self.core([]);s=self.s;ct=Contract(self.reg,Policy('composed'),fixture=True);w=witness(c,s)
        with self.assertRaises((ValueError,RuntimeError)):
            with Contract(self.reg).scope(c,s,[]):pass
        with ct.scope(c,s,[])as t:
            ids=t.plan_filter(c.clause_content_ids(list(w.bpe.token_ids)))
            with self.assertRaises((ValueError,RuntimeError)):t.plan_filter(ids)
            with self.assertRaises((ValueError,RuntimeError)):t.delivered(ids,ids[::-1],basis(0))
            with self.assertRaises((ValueError,RuntimeError)):
                with ct.scope(c,s,[]):pass
            failed=[]
            def foreign():
                try:t.delivered(ids,ids,basis(0))
                except (ValueError,RuntimeError):failed.append(True)
            th=threading.Thread(target=foreign);th.start();th.join();self.assertEqual(failed,[True]);t.delivered(ids,ids,basis(0));t.cleanup()
            with self.assertRaises((ValueError,RuntimeError)):t.cleanup()
        _,t,_,_=self.probe('composed',s=dataclasses.replace(s,revision=1),training=False);self.assertFalse(t.source_admitted)
    def test_no_readonly_admit(self):
        _,t,out,row=self.probe('preserve',rows=[{key(self.s)}],full=True,training=False)
        self.assertEqual(row,0);self.assertFalse(any(x['stage']=='g12_same_route_distinct_new_input'for x in t.log))

if __name__=='__main__':unittest.main()
