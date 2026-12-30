import os,copy,dataclasses,unittest,importlib.util,sys,threading
from pathlib import Path
import numpy as np
from candidate_v10 import *
from compact_v7 import compact_inventory
from salience_fixture_v9 import Fixture
from lifecycle_v8 import law_sources,Config as LC

class OwnerFixture:
    def __init__(self):self.tick=0
def owner_digest(c):return sha(canon({'fixture_tick':c.tick}))
Q=np.random.default_rng(42).normal(size=64).astype(np.float32)
class TestV10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets=os.environ.get('LANE1_GPT2_ASSETS','/tmp/lane1-ask-assets/data/gpt2')
        cls.fixture=Fixture(Path(__file__).resolve().parents[3],assets,3713,'informative')
        cls.rows=compact_inventory();cls.train=[s for s in cls.rows if s.split in ('fit','cal')]
        cls.src=cls.train[0]
    def bpe(self,src=None,scheme='v7'):
        src=src or self.src;ids,pieces=self.fixture.tokenize(src.raw)
        return BPEInput(src.source_id,src.revision,scheme,src.raw,ids,pieces)
    def controller(self,flags=Flags()):
        m=CandidateV10(flags);m.enroll_v7(self.train,seed=3713);return m
    def stock(self,bpe):
        return bpe.token_ids,tuple(range(len(bpe.token_ids)))
    def subset(self,bpe):
        from candidate_v10 import _g8
        g=_g8();f=parse_v7(bpe.raw);spans=[(s.start,s.end)for p in f.participants for s in(p.identity,p.measurement)]
        x=g.source_witness(bpe.raw,bpe.token_ids,bpe.pieces,spans)
        missing=set(x.protected);exclude={bpe.token_ids[i]for i in missing}
        # Actual occurrence witness fixture: choose first four distinct non-protected IDs.
        selected=[]
        for i in bpe.token_ids:
            if i not in exclude and i not in selected:selected.append(i)
            if len(selected)==4:break
        ix=tuple(i for i,t in enumerate(bpe.token_ids)if t in selected)
        return tuple(bpe.token_ids[i]for i in ix),ix
    def finish(self,tx,f,tick=1):
        p=tx.transport_plan(Q)
        return tx.physical_receipt(point=f.point,actual_ids=f.actual_ids,actual_sites=f.actual_sites,actual_query=p.query,
            tick_before=tick-1,tick_after=tick,eventful=True,adapter_receipt_sha=sha(canon(['fixture',tick])))
    def test_all_default_stock_and_no_observation(self):
        m=CandidateV10();c=OwnerFixture();b=self.bpe()
        with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);ids,ix=self.subset(b)
            f=tx.filter_plan('primary_clause',ids,ix);self.assertEqual(f.actual_ids,ids);self.assertEqual(f.actual_sites,ix)
            self.assertEqual(tx.sidecar_plan(Q).query_bytes,Q.tobytes())
            r,st=self.finish(tx,f);self.assertEqual(st,'observation_disabled')
            self.assertFalse(r.payload['output_authority']);self.assertFalse(r.payload['training_authority'])
        self.assertEqual(len(m._observations),0)
    def test_filter_exact_occurrences_and_matched_count(self):
        out=[]
        for mode in ('preserve','sham'):
            m=self.controller(Flags(filter=True,filter_mode=mode));c=OwnerFixture();b=self.bpe()
            with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
                tx=m.begin_source(o,b);ids,ix=self.subset(b);p=tx.filter_plan('primary_clause',ids,ix)
                self.assertEqual(p.status,'qualified_g8_'+mode);out.append(p)
                self.finish(tx,p)
        a,b=out;self.assertEqual(len(a.actual_ids),len(b.actual_ids));self.assertTrue(set(a.protected_sites)<=set(a.actual_sites))
        self.assertTrue(set(b.actual_sites).difference(b.stock_sites).isdisjoint(b.protected_sites))
        self.assertNotEqual(a.actual_sites,b.actual_sites)
        # Unknown ref, exact stock regardless opt-in.
        m=self.controller(Flags(filter=True,transport=True,sidecar=True));b=self.bpe(next(s for s in self.rows if s.category=='unknown_ref_geometry'))
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);ids,ix=self.subset(b);p=tx.filter_plan('primary_clause',ids,ix)
            self.assertEqual(p.actual_ids,ids);self.assertEqual(tx.sidecar_plan(Q).status,'unknown_ref')
            r,st=self.finish(tx,p);self.assertEqual(r.payload['delivered_query_sha'],sha(Q.tobytes()))
    def test_sidecar_only_observation_transaction_and_revision(self):
        m=self.controller(Flags(sidecar=True,observation=True));b=self.bpe();c=OwnerFixture()
        with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));s=tx.sidecar_plan(Q)
            self.assertEqual(s.query_bytes,Q.tobytes());self.assertEqual(s.payload['scheme'],'v7')
            r,st=self.finish(tx,f,1);self.assertEqual(st,'observed_no_training_authority')
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));p=tx.transport_plan(Q)
            with self.assertRaises(ValueError):tx.physical_receipt(point=f.point,actual_ids=f.actual_ids[:-1],actual_sites=f.actual_sites[:-1],actual_query=p.query,tick_before=1,tick_after=2,eventful=True,adapter_receipt_sha='a'*64)
            self.assertEqual(len(m._observations),1)
        # aborted transaction no partial ledger update. Explicit next source revision.
        revised=dataclasses.replace(self.src,revision=1,raw=self.src.raw.replace(b'mass 3',b'mass 5'))
        nb=self.bpe(revised)
        with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            with self.assertRaises(ValueError):m.begin_source(o,nb)
            tx=m.begin_source(o,nb,expected_revision=0);f=tx.filter_plan('primary_clause',*self.stock(nb));self.finish(tx,f,2)
        self.assertEqual(len(m._history),2);self.assertEqual(len(m._observations),2)
        self.assertTrue(all(not r['enrolled_for_training']for r in m._observations))
        self.assertEqual(len(m._v7._ledger),48)
    def test_all_planned_deliveries_must_be_verified(self):
        m=self.controller(Flags(observation=True));b=self.bpe()
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);a=tx.filter_plan('primary_clause',*self.stock(b));z=tx.filter_plan('fallback_sdr',*self.stock(b));t=tx.transport_plan(Q)
            with self.assertRaises(ValueError):tx.physical_receipt(point=a.point,actual_ids=a.actual_ids,actual_sites=a.actual_sites,actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='c'*64)
            self.assertEqual(len(m._observations),0)
            tx.record_delivery(z.point,z.actual_ids,z.actual_sites)
            r,st=tx.physical_receipt(point=a.point,actual_ids=a.actual_ids,actual_sites=a.actual_sites,actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='c'*64)
            self.assertEqual(len(r.payload['all_filter_deliveries']),2)
    def test_transport_independent_and_address_invalidated(self):
        m=self.controller(Flags(transport=True,address_provenance=True));b=self.bpe()
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));t=tx.transport_plan(Q)
            self.assertTrue(t.changed);self.assertAlmostEqual(float(np.linalg.norm(t.query)),float(np.linalg.norm(Q)),places=6)
            self.assertAlmostEqual(float(np.linalg.norm(t.matched_sham)),float(np.linalg.norm(Q)),places=6)
            self.assertEqual(tx.accept_cleanup(object(),object()).status,'transport_invalidates_selected_address')
            r,_=tx.physical_receipt(point=f.point,actual_ids=f.actual_ids,actual_sites=f.actual_sites,actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='b'*64)
            self.assertIsNone(r.payload['actual_cleanup_telemetry'])
    def test_v8_modular_sidecar_no_v7_transport(self):
        m=CandidateV10(Flags(sidecar=True,transport=True));m.configure_v8(LC(enabled=True))
        first=law_sources(0,{'Dawn':'direct','Night':'reverse'});m.append_v8_window(first,0)
        m.append_v8_window(law_sources(1,{'Dawn':'direct','Night':'reverse'}),1)
        b=self.bpe(first[0],'v8')
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));s=tx.sidecar_plan(Q);t=tx.transport_plan(Q)
            self.assertEqual(s.payload['scheme'],'v8');self.assertEqual(s.query_bytes,Q.tobytes());self.assertEqual(t.query_bytes,Q.tobytes())
            self.assertEqual(t.status,'incompatible_v8_property_sidecar_no_transport')
            tx.physical_receipt(point=f.point,actual_ids=f.actual_ids,actual_sites=f.actual_sites,actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='d'*64)
    def test_clause_typing_diagnostic_preserves_actual_second_event(self):
        m=self.controller(Flags(sidecar=True));b=self.bpe();f=parse_v7(b.raw)
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);d=tx.diagnose_clauses([(0,f.question.start),(f.question.start,f.question.end)])
            self.assertEqual([x['kind']for x in d.payload['clauses']],['observed_entity_event_clause','literal_task_query_only'])
            self.assertTrue(d.preserve_all);self.assertFalse(d.routing_authority)
            z=tx.filter_plan('primary_clause',*self.stock(b));self.finish(tx,z)
        # Actual second event unsupported by finite single-event grammar: no guessed task-only clause.
        raw=b'Dawn file: Ari ref R00 mass 3 tags metal smooth sent a parcel to Bo ref R01 mass 7 tags wood rough. Bo received a second parcel from Cora. Report the sender kind.'
        ids,pieces=self.fixture.tokenize(raw);u=BPEInput('two-events',0,'v7',raw,ids,pieces)
        parts=[];left=0
        for i,c in enumerate(raw):
            if c==46:parts.append((left,i+1));left=i+1
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,u);d=tx.diagnose_clauses(parts)
            self.assertTrue(all(x['kind']=='unknown_or_untyped_clause'for x in d.payload['clauses']))
            self.assertTrue(d.preserve_all);self.assertFalse(d.routing_authority)
            z=tx.filter_plan('primary_clause',*self.stock(u));self.finish(tx,z)
    def test_explicit_unknown_observed_pending_never_fixture_promotion(self):
        m=CandidateV10(Flags(observation=True,observe_unknown=True,filter=True,transport=True));m.configure_v8(LC(enabled=True))
        src=law_sources(0,{'Dawn':'direct','Night':'reverse'})[0];b=self.bpe(src,'v8')
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);p=tx.filter_plan('primary_clause',*self.stock(b));self.assertEqual(p.actual_ids,b.token_ids)
            r,st=self.finish(tx,p)
            self.assertEqual(st,'observed_unqualified_pending_no_authority')
        self.assertTrue(m._observations[0]['unqualified_pending']);self.assertFalse(m._observations[0]['enrolled_for_training'])
        with self.assertRaises(ValueError):m.admit_observed_v8_window([(src.source_id,0,'fit')],0)
        self.assertEqual(len(m._v8.live),0)
    def test_weighting_actual_join_and_fixture_separation(self):
        m=self.controller(Flags(weighting=True,weight_mode='fixed'));m.configure_v9('pooled_marker',SalienceConfig(enabled=True))
        b=self.bpe();w=self.fixture.receipt(self.src)
        # Fixture owner digest matches fixture TokenInput, not native evidence.
        with m.owner_scope(OwnerFixture(),lambda c:self.fixture.owner_sha,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));p=tx.weight_plan(f.point,w)
            self.assertEqual(p.status,'bounded_source_salience');self.assertNotEqual(p.weights_bytes,w.weight_bytes)
            t=tx.transport_plan(Q)
            with self.assertRaises(ValueError):tx.physical_receipt(point=f.point,actual_ids=f.actual_ids,actual_sites=f.actual_sites,actual_query=t.query,actual_pretemporal_analog=p.analog,actual_weights=w.weights,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='e'*64)
            tx.physical_receipt(point=f.point,actual_ids=f.actual_ids,actual_sites=f.actual_sites,
                actual_query=t.query,actual_pretemporal_analog=p.analog,actual_weights=p.weights,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='e'*64)
        with m.owner_scope(OwnerFixture(),lambda c:self.fixture.owner_sha,self.fixture.provider_sha,evidence='native_adapter')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));p=tx.weight_plan(f.point,w)
            self.assertEqual(p.status,'owner_provider_or_evidence_refused');self.assertEqual(p.weights_bytes,w.weight_bytes)
    def test_snapshot_budget_and_owner_scope(self):
        m=CandidateV10(Flags(max_snapshot_bytes=1024))
        s=m.snapshot()
        with self.assertRaises(ValueError):m.enroll_v7(self.train,seed=3713)
        self.assertTrue(m.verify_snapshot(s))
        m=self.controller(Flags(observation=True,max_observations=1));b=self.bpe()
        with m.owner_scope(OwnerFixture(),owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b));self.finish(tx,f,1)
            s=m.snapshot()
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b))
            with self.assertRaises(ValueError):self.finish(tx,f,2)
            self.assertTrue(m.verify_snapshot(s))
        with self.assertRaises(ValueError):m.begin_source(o,b)
    def test_actual_g7_live_object_certificate_fixture(self):
        # Actual pinned G7 classes, tiny synthetic readout bank only; NO native Flat owner.
        import torch
        base=Path(__file__).resolve().parent.parent
        for name,path in [('provenance',base/'blue_hmce_pole_provenance/provenance.py'),('address_provenance_v10_test',base/'blue_hmce_address_provenance/address_provenance.py')]:
            spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
        G7=sys.modules['address_provenance_v10_test'].AddressProvenance
        class RO:
            def __init__(self):
                self.w_ca3_attractors=torch.stack((torch.tensor(Q),torch.tensor(Q)*-1))
                self.w_ca3_salience=torch.ones(2);self.last_top_pole_idx=1
        c=OwnerFixture();c.dendritic_plateau_readout=RO()
        m=self.controller(Flags(address_provenance=True));b=self.bpe()
        with m.owner_scope(c,owner_digest,self.fixture.provider_sha,evidence='fixture')as o:
            tx=m.begin_source(o,b);f=tx.filter_plan('primary_clause',*self.stock(b))
            g=G7(c,b.raw_sha,lambda r:None);g.thread=threading.get_ident()
            v,info=g.cleanup(lambda: (c.dendritic_plateau_readout.w_ca3_attractors[1].clone(),[]))
            # G7 captures only identity of actual selected tensor returned in info.
            self.assertIsNone(g.witness.selected_row(v))
            p=c.dendritic_plateau_readout.w_ca3_attractors[1].clone()
            v,info=g.cleanup(lambda:(p,[(.99,p)]))
            c.last_selected_ca3_pole_indices=[0];g.telemetry(lambda vs,res:None,[v],[.99]);g.prepare_result((v,[v],None))
            a=tx.accept_cleanup(g,v);self.assertEqual(a.actual_selected_row,1);self.assertFalse(a.output_authority)
            self.assertEqual(a.status,'fixture_g7_selected_object_telemetry_only')
            clone=tx.accept_cleanup(g,v.clone());self.assertIsNone(clone.actual_selected_row)
            # Changed live bank version must invalidate exact certificate.
            c.dendritic_plateau_readout.w_ca3_attractors[0,0]+=1
            stale=tx.accept_cleanup(g,v);self.assertIsNone(stale.actual_selected_row)
            self.assertEqual(stale.status,'stale_or_wrong_g7_certificate')
            t=tx.transport_plan(v.numpy());r,_=tx.physical_receipt(point=f.point,actual_ids=f.actual_ids,actual_sites=f.actual_sites,actual_query=t.query,tick_before=0,tick_after=1,eventful=True,adapter_receipt_sha='f'*64)
            self.assertIsNone(r.payload['actual_cleanup_telemetry'])
            g.witness.close()
if __name__=='__main__':unittest.main()
