import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ..hkb.bound_world import world,report,HOME,read_packet
from ..hkb.superposition import Memory,_probe
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..hkb.compact_hybrid import CompactPage,_wire,_coordinate,_pack,RAW
from ..hkb.compact_batch import FactorCache
from ..purple_hkb_complete_issuance_jan01.test_complete import fixture
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from .adapter import Coordinator,CompactView,validate_pages

class Tests(unittest.TestCase):
    def setUp(self):
        self.w,self.memory,self.routes=fixture(21701)
        self.interface=BodyInterface(self.memory,self.w.body)
        self.co=Coordinator(self.interface,21701,200000,1000000)
        self.key=(*HOME,'sense','agent','duplicate','patient')
    def ops(self,who='held-1'):
        from ..purple_hkb_delta_issuance_jan01.issuance import Write
        return tuple(Write(report('obs-'+who,g,who,self.w.states['held-2'],revision=1),0)for g in ('red','blue'))
    def test_complete_competitors_and_exact_reads(self):
        common=self.interface.propose(self.routes,top_k=16)
        self.assertEqual(common.status,'ambiguous')
        for view in self.co.views.values():
            self.assertTrue(view.current())
            rows=view.candidate_rows(self.routes[0],FactorCache(8<<20))
            expected=common.routes[0]['hits']
            self.assertEqual({r['address']for r in rows},{r['address']for r in expected})
            self.assertIn(self.key,{r['address']for r in rows})
            for r in rows:
                e=next(x for x in expected if x['address']==r['address'])
                self.assertAlmostEqual(r['distance'],e['distance'],places=8)
                self.assertEqual(r['pins'],e['pins'])
            self.assertEqual(view.read_batch((self.key,))[0][0],'recovered')
    def test_omitted_and_suppressed_competitor_refused(self):
        self.co.write(self.ops());p=self.co.gate.pending
        def omit(mode,draft):
            if mode!='sticky':return draft
            pages=[]
            for page in draft.pages:
                if not any(s.key==self.key for s in page.slots):pages.append(page);continue
                slots=tuple(s for s in page.slots if s.key!=self.key)
                if slots:
                    candidate=CompactPage.capture(page.owner,slots,page.width,page.seed,page.geo)
                    self.assertIsNotNone(candidate);pages.append(candidate)
            with self.assertRaisesRegex(ValueError,'incomplete compact source inventory'):
                validate_pages(tuple(pages),p.root,self.w.body,self.co.views[mode])
            return replace(draft,pages=tuple(pages))
        with self.assertRaisesRegex(ValueError,'incomplete compact source inventory'):self.co.resume(draft_transform=omit)
        self.assertIs(self.co.gate.pending,p);self.assertFalse(any(v.current()for v in self.co.views.values()))
        def suppress(mode,draft):
            if mode!='sticky':return draft
            pages=[]
            for page in draft.pages:
                if not any(s.key==self.key for s in page.slots):pages.append(page);continue
                fields={s.key:factual(page.owner,_probe(s.key)).paired for s in page.slots}
                old=fields[self.key];fields[self.key]=Field(tuple((i,(l+1)%64,(0.,0.,1.))for i,l,w in old.rows))
                ords,x=_coordinate(page.slots,page.width,page.seed,page.geo,fields)
                prefix=np.packbits(((ords[:,None]>>np.arange(6))&1).astype(np.uint8).ravel(),bitorder='little').tobytes()
                payload=prefix+_pack(x,RAW,1.)
                h=sha256(_wire(page.owner,page.slots,page.width,page.seed,page.geo,RAW,payload)).hexdigest()
                forged=replace(page,mode=RAW,payload=payload,seal=h);object.__setattr__(forged,'_validated',h);pages.append(forged)
            return replace(draft,pages=tuple(pages))
        with self.assertRaisesRegex(ValueError,'suppressed compact source field'):self.co.resume(draft_transform=suppress)
        self.assertIs(self.co.gate.pending,p);self.co.resume()
        self.assertTrue(all(v.current()for v in self.co.views.values()))
    def test_epoch_advance_identical_authoritative_m(self):
        from ..purple_hkb_delta_issuance_jan01.issuance import Write
        w=world(21703,12,reserved=('spare',));m=Memory.acquire(w.body,('sense',),seed=21703)
        co=Coordinator(BodyInterface(m,w.body),21703,200000,1000000)
        old=co.views['sticky'];state=w.states['held-0']
        co.write((Write(report('obs-spare','red','spare',state),None),))
        self.assertFalse(old.current());new=co.resume()['sticky']
        self.assertNotEqual(new.epoch,old.epoch)
        self.assertEqual(new.generation,old.generation);self.assertEqual(new.source_seal,old.source_seal)
        self.assertNotEqual(new.geometry_seal,old.geometry_seal);self.assertFalse(old.current());self.assertTrue(new.current())
        self.assertTrue(all(p is q for p,q in zip(old.pages,new.pages,strict=True)))
    def test_replay_same_epoch_and_hash_retires_old_view(self):
        from ..purple_hkb_delta_issuance_jan01.issuance import Write
        old=self.co.views['sticky']
        receipt=self.w.receipts['held-0'][0];raw=self.w.body._atlas._sources[receipt[0]].record.raw
        self.co.write((Write(raw,receipt[1]),))
        new=self.co.resume()['sticky']
        self.assertEqual((new.epoch,new.generation,new.source_seal),(old.epoch,old.generation,old.source_seal))
        self.assertFalse(old.current());self.assertTrue(new.current())
    def test_budget_pending_and_explicit_retry(self):
        old=self.co.views['sticky'];cap=max(v.allocation()['combined']for v in self.co.views.values())
        self.co.write(self.ops());p=self.co.gate.pending;self.assertFalse(old.current())
        with self.assertRaises(ValueError):self.co.resume(total_budget=cap//2)
        self.assertIs(self.co.gate.pending,p);self.assertEqual(old.read_batch((self.key,))[0][0],'stale_or_pending')
        frame=self.interface.read(read_packet('duplicate'))
        self.assertEqual(frame.geometry['status'],'pending_memory')
        self.assertEqual(self.interface.propose(self.routes).status,'pending_memory')
        self.co.resume(total_budget=1000000);self.assertTrue(self.co.views['sticky'].current())
    def test_original_exact_budget_crossed_by_committed_source_growth(self):
        from ..purple_hkb_delta_issuance_jan01.issuance import Write
        w=world(21709,12,reserved=('spare',));m=Memory.acquire(w.body,('sense',),seed=21709)
        interface=BodyInterface(m,w.body);co=Coordinator(interface,21709,200000,1000000)
        cap=max(v.allocation()['combined']for v in co.views.values());co.total_budget=cap
        old=co.views['sticky'];co.write((Write(report('obs-spare','red','spare',w.states['held-0']),None),))
        pending=co.gate.pending
        self.assertEqual(pending.source_seal,old.source_seal)
        self.assertGreater(pending.epoch,old.epoch)
        with self.assertRaises(ValueError):co.resume()
        self.assertIs(co.gate.pending,pending);self.assertEqual(co.total_budget,cap)
        self.assertFalse(old.current());self.assertEqual(interface.read(read_packet('spare')).geometry['status'],'pending_memory')
        co.resume(total_budget=cap+4096)
        self.assertTrue(co.views['sticky'].current())
        self.assertEqual(co.views['sticky'].generation,old.generation)
    def test_atlas_corruption_between_commit_and_compact_resume(self):
        self.co.write(self.ops());p=self.co.gate.pending
        self.w.body._atlas._index=dict(self.w.body._atlas._index)
        with self.assertRaises(ValueError):self.co.resume()
        self.assertIs(self.co.gate.pending,p);self.assertTrue(all(not v.current()for v in self.co.views.values()))
    def test_partial_source_transaction_rollback_retains_old_view(self):
        old=self.co.views['sticky'];before=self.w.body.dumps();a,b=self.ops()
        with self.assertRaises(ValueError):self.co.write((a,replace(b,expected_prior=99)))
        self.assertIsNone(self.co.gate.pending);self.assertEqual(self.w.body.dumps(),before)
        self.assertTrue(old.current());self.assertEqual(old.read_batch((self.key,))[0][0],'recovered')
        self.co.write(self.ops());self.co.resume();self.assertFalse(old.current())
    def test_prebootstrap_atlas_index_suppression(self):
        w,m,q=fixture(21705)
        from ..hkb.body import _id
        key=('event',_id('lab','dup'));w.body._atlas._index[key]=w.body._atlas._index[key][:1]
        with self.assertRaises(ValueError):BodyInterface(m,w.body)
    def test_postissue_atlas_replacement_stales_all_views(self):
        self.w.body._atlas._index=dict(self.w.body._atlas._index)
        for v in self.co.views.values():
            self.assertFalse(v.current());self.assertEqual(v.read_batch((self.key,))[0][0],'stale_or_pending')
    def test_forged_view_not_registered(self):
        old=self.co.views['sticky'];other=CompactView._publish(self.co,old.issuer,old._draft,dict(old.common))
        self.assertFalse(other.current());self.assertTrue(old.current())
    def test_prior_rehashed_page_cannot_be_reissued(self):
        old=self.co.views['flat'];page=old.pages[0]
        self.co.write(self.ops());p=self.co.gate.pending
        payload=bytes([page.payload[0]^1])+page.payload[1:]
        forged_seal=sha256(_wire(page.owner,page.slots,page.width,page.seed,page.geo,page.mode,payload)).hexdigest()
        object.__setattr__(page,'payload',payload);object.__setattr__(page,'seal',forged_seal);object.__setattr__(page,'_validated',forged_seal)
        self.assertFalse(old.intact())
        with self.assertRaisesRegex(ValueError,'foreign or altered prior compact view'):self.co.resume()
        self.assertIs(self.co.gate.pending,p);self.assertFalse(any(v.current()for v in self.co.views.values()))
    def test_strict_content_pins_cache_does_not_reuse_old_fields(self):
        old=self.co.views['sticky'];cache=FactorCache(8<<20);k=(*HOME,'sense','agent','held-1','patient')
        before=old.read_batch((k,),cache)[0][1]
        self.co.write(self.ops());new=self.co.resume()['sticky'];after=new.read_batch((k,),cache)[0][1]
        self.assertNotEqual(before,after);self.assertFalse(old.current())
        f=factual(self.w.body,_probe(k)).paired
        from ..purple_hkb_complete_issuance_jan01.complete import _same_field
        self.assertTrue(_same_field(after,f))
        # A mask change alters the structural signature, even if the page
        # retains width/mode. Old inverse never qualifies new coordinates.
        state=dict(self.w.states['held-2']);extra=next(i for i in range(64)if i not in state);state[extra]=(.2,.3,.5)
        from ..purple_hkb_delta_issuance_jan01.issuance import Write
        misses=cache.stats['misses']
        self.co.write(tuple(Write(report('obs-held-1',g,'held-1',state,revision=2),1)for g in ('red','blue')))
        later=self.co.resume()['sticky'];found=later.read_batch((k,),cache)[0][1]
        self.assertGreater(cache.stats['misses'],misses)
        self.assertTrue(_same_field(found,factual(self.w.body,_probe(k)).paired))
if __name__=='__main__':unittest.main()
