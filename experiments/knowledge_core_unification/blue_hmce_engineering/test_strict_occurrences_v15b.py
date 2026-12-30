"""Adversarial actual native BPE/clause/readout fixture (not native whole owner)."""
import collections,dataclasses,unittest,threading
import torch
from test_native_read_v11 import Mini,Fixture,REPO,ASSETS
from test_apical_cache_v12d import Fixture as CacheFixture
from strict_occurrences_v15b import *
from g12_source_panel import inventory,category,key
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=Fixture(REPO,ASSETS/'data/gpt2');cls.ss=inventory('A')+inventory('B');cls.reg=Registry(cls.ss)
        cls.src=cls.ss[0];cls.foreign=next(x for x in cls.ss if key(x)!=key(cls.src)and x.split=='train');cls.unknown=next(x for x in cls.ss if category(x)=='unknown_ref');cls.novel=next(x for x in cls.ss if category(x)=='new_partner');cls.held=next(x for x in cls.ss if category(x)=='known_paraphrase')
    def core(self):
        c=Mini(self.f);old=CacheFixture();c.dendritic_plateau_readout=old.dendritic_plateau_readout;c.q=old.q.clone();return c
    def test_exact_native_source_occurrence_inventory(self):
        c=self.core();repeats=0
        for s in self.ss:
            w=witness(c,s);o=actual_stock(c,w);p=protected_plan(w,o,True)
            self.assertTrue(ordered_occurrence(w.bpe.token_ids,o.sites,o.ids));self.assertTrue(ordered_occurrence(w.bpe.token_ids,p.sites,p.ids))
            self.assertTrue(all(i in p.sites for g in w.sites for i in g));repeats+=int(len(set(o.ids))<len(o.ids))
        self.assertGreater(repeats,0)
    def test_membership_only_attacks_refused(self):
        c=self.core();w=witness(c,self.src);o=actual_stock(c,w)
        self.assertGreater(len(o.ids),4);dup=next(i for i,t in enumerate(o.ids)if o.ids.count(t)>1);other=next(i for i,t in enumerate(o.ids)if i!=dup and t==o.ids[dup]);different=next(i for i,t in enumerate(o.ids)if t!=o.ids[dup]);self.assertEqual(o.ids[dup],o.ids[other])
        attacks=[]
        ids=list(o.ids);ids[dup],ids[different]=ids[different],ids[dup];attacks.append((o.sites,tuple(ids),'reorder distinct IDs'))
        attacks.append((o.sites+(o.sites[-1],),o.ids+(o.ids[-1],),'repeat occurrence'))
        attacks.append((o.sites[:dup]+o.sites[dup+1:],o.ids[:dup]+o.ids[dup+1:],'drop repeated occurrence'))
        sites=list(o.sites);sites[dup],sites[other]=sites[other],sites[dup];attacks.append((tuple(sites),o.ids,'reorder equal IDs with identical list bytes'))
        sites=list(o.sites);sites[other]=sites[dup];attacks.append((tuple(sites),o.ids,'substitute repeated ID site'))
        self.assertTrue(all(all(i in w.bpe.token_ids for i in a[1])for a in attacks),'old membership-only witness admits all constructed attacks')
        for sites,ids,label in attacks:
            with self.subTest(label=label),self.assertRaises((ValueError,RuntimeError)):stock_occurrence(c,w,ids,sites)
    def test_stock_unknown_can_actually_return_foreign_trace_scoped_refuses(self):
        c=self.core();before=bank_snapshot(c);q=c.q;stock=bare_stock_unknown_baseline(c,q)
        self.assertEqual(stock['actual_row'],0);self.assertEqual(stock['actual_resolved_row'],0);self.assertEqual(stock['trace'],[3,4,5]);self.assertEqual(stock['trace_status'],'unique');self.assertEqual(stock['actual_cue_sha'],stock['actual_selected_pole_sha']);self.assertFalse(stock['source_authority']);self.assertTrue(stock['actual_foreign_row_possible'])
        b=bank_snapshot(c);self.assertEqual(b['bank'],before['bank']);self.assertEqual(b['tick'],before['tick'])
        scope=StrictFixture(self.reg,Policy('composed'),fixture=True)
        for src in (self.unknown,self.novel,dataclasses.replace(self.src,revision=1),dataclasses.replace(self.src,raw=self.src.raw+b' Extra.')):
            with scope.request(c,src,[{key(self.foreign)}])as r:
                self.assertIsInstance(r,Refusal);self.assertFalse(r.actual_foreign_fallback);self.assertEqual(r.native_cleanup_calls,0);self.assertIsNone(r.selected_row);self.assertFalse(r.experiment_executed)
                self.assertEqual(bank_snapshot(c),b)
            self.assertEqual(bank_snapshot(c),b)
    def test_train_empty_eligible_bank_real_native_no_match(self):
        c=self.core();scope=StrictFixture(self.reg,Policy('composed'),fixture=True);w=witness(c,self.src);stock=actual_stock(c,w)
        with scope.request(c,self.src,[{key(self.foreign)}],training=True)as r:
            p=r.begin(stock.sites,stock.ids);r.delivery('stimulus',p.sites,p.ids);r.delivery('sdr',p.sites,p.ids);q=c.compute_stimulus_vec64(list(p.ids));sdr=c.dendritic_plateau_readout._compute_cortical_sdr2048(list(p.ids));out,row=r.cleanup(q,sdr)
            self.assertIsNone(row);self.assertEqual(c.dendritic_plateau_readout.last_top_pole_idx,-1);self.assertTrue(c.dendritic_plateau_readout.last_ca3_no_match)
            log=next(x for x in r.t.log if x['stage']=='cleanup');self.assertEqual(log['eligible'],[]);self.assertFalse(log['foreign_fallback']);self.assertFalse(log['actual_positive']);self.assertFalse(any(x['stage']=='g12_same_route_distinct_new_input'for x in r.t.log))
    def test_known_held_empty_route_not_automatic_cue(self):
        c=self.core();scope=StrictFixture(self.reg,Policy('composed'),fixture=True);b=bank_snapshot(c)
        with scope.request(c,self.held,[{key(self.foreign)}])as r:
            self.assertIsInstance(r,Refusal);self.assertEqual(r.status,'scoped_read_without_actual_eligible_row_refused_before_native_experiment');self.assertEqual(r.native_cleanup_calls,0)
        self.assertEqual(bank_snapshot(c),b)
        with scope.request(c,self.held,[{key(self.held)}],training=True)as r:self.assertIsInstance(r,Refusal)
    def test_actual_protected_delivery_multiplicity_and_stage_refusal(self):
        c=self.core();scope=StrictFixture(self.reg,Policy('composed'),fixture=True);w=witness(c,self.src);stock=actual_stock(c,w)
        with scope.request(c,self.src,[{key(self.foreign)}],training=True)as r:
            p=r.begin(stock.sites,stock.ids);self.assertGreater(len(p.sites),len(stock.sites));b=bank_snapshot(c)
            with self.assertRaises((ValueError,RuntimeError)):r.cleanup(c.q,torch.zeros(2048))
            with self.assertRaises((ValueError,RuntimeError)):r.delivery('stimulus',p.sites,p.ids[::-1])
            with self.assertRaises((ValueError,RuntimeError)):r.delivery('sdr',p.sites+(p.sites[-1],),p.ids+(p.ids[-1],))
            self.assertEqual(bank_snapshot(c),b)
            r.delivery('stimulus',p.sites,p.ids)
            with self.assertRaises((ValueError,RuntimeError)):r.delivery('stimulus',p.sites,p.ids)
            failed=[]
            def foreign():
                try:r.delivery('sdr',p.sites,p.ids)
                except (ValueError,RuntimeError):failed.append(True)
            th=threading.Thread(target=foreign);th.start();th.join();self.assertEqual(failed,[True]);r.delivery('sdr',p.sites,p.ids)
            q=c.compute_stimulus_vec64(list(p.ids));sdr=c.dendritic_plateau_readout._compute_cortical_sdr2048(list(p.ids));r.cleanup(q,sdr)
        with self.assertRaises((ValueError,RuntimeError)):r.delivery('sdr',p.sites,p.ids)
    def test_missing_cue_occurrence_refuses_before_native_cleanup(self):
        c=self.core();scope=StrictFixture(self.reg,Policy('cue'),fixture=True);w=witness(c,self.src);stock=actual_stock(c,w);before=bank_snapshot(c)
        with scope.request(c,self.src,[{key(self.foreign)}],training=True)as r:
            p=r.begin(stock.sites,stock.ids);r.delivery('stimulus',p.sites,p.ids);r.delivery('sdr',p.sites,p.ids);z=r.cleanup(c.q,torch.zeros(2048));self.assertIsInstance(z,Refusal);self.assertEqual(z.native_cleanup_calls,0);self.assertEqual(bank_snapshot(c),before)
    def test_native_activation_closed_and_nonkeyed_not_isolation(self):
        with self.assertRaises((ValueError,RuntimeError)):StrictFixture(self.reg,Policy('composed'))
        with self.assertRaises((ValueError,RuntimeError)):StrictFixture(self.reg,Policy('preserve'),fixture=True)
        with self.assertRaises((ValueError,RuntimeError)):StrictFixture(self.reg,Policy('stock'),fixture=True)
if __name__=='__main__':unittest.main()
