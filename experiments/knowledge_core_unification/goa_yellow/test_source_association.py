"""Detached external-owner association acceptance matrix; never real events."""
from dataclasses import replace
from hashlib import sha256
import unittest
from .source_association import ExternalAssociationAdapter,AssociationRow,AssociationBatch
from .test_nested_handoff import Harness,load,fixture
from ziwago.memory.native_knowledge_core import Event

class SourceHarness:
    def __init__(self,core):
        self.x=Harness(core);x=self.x;rows=[]
        # Harness explicitly acquires synthetic Event fixture values. This
        # detached ledger records those specified fixture events, not a
        # reconstructed real archive or a source authority implementation.
        for i,(l,s) in enumerate(zip(x.env.leaves,x.cut.sources)):
            p=next(p for p in x.bank.pages if p.key=='page-'+l.fact.id)
            e=Event(p.code.fingerprint,i+1,p.zone,1,1,.9,True)
            self_receipt=sha256(('fixture-event:'+l.fact.id).encode()).hexdigest()
            rows.append(AssociationRow(l.node,l.ordinal,l.fact,s,e,self_receipt))
        c=x.cut
        self.batch=AssociationBatch(c.origin,c.authority,c.clock,c.world,c.owner,c.bank,c.epoch,c.tick,c.cortex_tick,c.bank_revision,c.snapshot,c.envelope_seal,x.env.law_digest,tuple(rows))
        self.ledger={r.fact.id:r for r in rows};self.calls=0
    def auth(self,b,row,page):
        self.calls+=1
        return self.ledger.get(row.fact.id)==row and page.event==row.acquisition_event.key
    def adapter(self,**kwargs):
        x=self.x;opts=dict(read_batch=lambda:self.batch,authenticate_acquisition=self.auth,authority=x.auth,clock=x.clock,owner=x.owner,bank=x.bank,allow_fixture=True);opts.update(kwargs)
        return ExternalAssociationAdapter(**opts)
    def admit(self,adapter=None):
        x=self.x;return (adapter or self.adapter()).admit(x.world,x.env,x.inputs)

class SourceAssociation(unittest.TestCase):
    def setUp(self):
        self.c=load()
        if self.c is None:self.skipTest('exact HKB_CORE_FILE required')
    def test_external_adapter_to_nested_guard(self):
        s=SourceHarness(self.c);x=s.x;a=s.adapter();v=s.admit(a)
        self.assertEqual(v.receipt_count,5);self.assertEqual(len(v.groups),4)
        self.assertEqual(v.groups[0],('group-p',('p0','p1')))
        self.assertFalse(v.independent_evidence_qualified);self.assertFalse(v.execution_permitted)
        self.assertEqual(v.cut.sources,x.cut.sources)
        g=x.guard(capture_current=a.bind_capture(x.world,x.env,x.inputs));t=x.issue(g);fresh=g.consume(t)
        self.assertEqual(len(fresh.steps),5);self.assertEqual(x.bank.fingerprint(),x.before)
    def test_all_leaf_order_generation_and_catalog(self):
        for case in ('missing','extra','permuted','duplicate','generation','scope','world-same-digest','law-catalog','seal','foreign-bank','foreign-owner','clock','bank-revision'):
            with self.subTest(case=case):
                s=SourceHarness(self.c);b=s.batch
                if case=='missing':b=replace(b,rows=b.rows[:-1])
                elif case=='extra':b=replace(b,rows=b.rows+(b.rows[-1],))
                elif case=='permuted':b=replace(b,rows=b.rows[::-1])
                elif case=='duplicate':b=replace(b,rows=(b.rows[0],)+b.rows[:-1])
                elif case=='generation':b=replace(b,snapshot=replace(b.snapshot,generation='other'))
                elif case=='scope':b=replace(b,snapshot=replace(b.snapshot,scope_version='other'))
                elif case=='world-same-digest':
                    w=fixture(self.c);self.assertEqual(w.version,b.world.version);b=replace(b,world=w)
                elif case=='law-catalog':b=replace(b,law_digest='f'*64)
                elif case=='seal':b=replace(b,envelope_seal='d'*64)
                elif case=='foreign-bank':b=replace(b,bank=object())
                elif case=='foreign-owner':b=replace(b,owner=object())
                elif case=='clock':b=replace(b,clock=object())
                else:b=replace(b,bank_revision=b.bank_revision+1)
                s.batch=b
                with self.assertRaises(ValueError):s.admit()
    def test_receipt_identity_group_and_physical_observation(self):
        for case in ('group','fact','reuse-event','reuse-observer-receipt','reuse-source-receipt','zero-spikes','zero-mesh','zero-energy','nondelivery','future-event','wrong-event-source','wrong-role-order','forged-event-receipt','forged-association-receipt','fixture-live','auth-refusal'):
            with self.subTest(case=case):
                s=SourceHarness(self.c);b=s.batch;r=b.rows[1];r0=b.rows[0];a=s.adapter()
                if case=='group':r=replace(r,native=replace(r.native,group='invented-group'))
                elif case=='fact':r=replace(r,fact=r0.fact)
                elif case=='reuse-event':r=replace(r,acquisition_event=r0.acquisition_event)
                elif case=='reuse-observer-receipt':r=replace(r,observed_event_receipt=r0.observed_event_receipt)
                elif case=='reuse-source-receipt':r=replace(r,native=replace(r.native,receipt_sha=r0.native.receipt_sha))
                elif case=='zero-spikes':r=replace(r,acquisition_event=replace(r.acquisition_event,spikes=0))
                elif case=='zero-mesh':r=replace(r,acquisition_event=replace(r.acquisition_event,mesh_tags=0))
                elif case=='zero-energy':r=replace(r,acquisition_event=replace(r.acquisition_event,energy=0.))
                elif case=='nondelivery':r=replace(r,acquisition_event=replace(r.acquisition_event,local_delivery=False))
                elif case=='future-event':r=replace(r,acquisition_event=replace(r.acquisition_event,tick=b.tick+1))
                elif case=='wrong-event-source':r=replace(r,acquisition_event=replace(r.acquisition_event,source='f'*64))
                elif case=='wrong-role-order':r=replace(r,native=replace(r.native,addresses=r.native.addresses[::-1]))
                elif case=='forged-event-receipt':r=replace(r,observed_event_receipt='a'*64)
                elif case=='forged-association-receipt':r=replace(r,native=replace(r.native,receipt_sha='b'*64))
                elif case=='fixture-live':a=s.adapter(allow_fixture=False)
                else:a=s.adapter(authenticate_acquisition=lambda *a:False)
                s.batch=replace(b,rows=(r0,r)+b.rows[2:])
                with self.assertRaises(ValueError):s.admit(a)
    def test_cut_drift_and_epoch_aba(self):
        s=SourceHarness(self.c);b=s.batch;rows=iter((b,replace(b,epoch=b.epoch+1)))
        with self.assertRaises(ValueError):s.admit(s.adapter(read_batch=lambda:next(rows)))
        s=SourceHarness(self.c);x=s.x;a=s.adapter();g=x.guard(capture_current=a.bind_capture(x.world,x.env,x.inputs));t=x.issue(g)
        s.batch=replace(s.batch,epoch=s.batch.epoch+2)
        with self.assertRaises(ValueError):g.consume(t)
        with self.assertRaises(ValueError):g.consume(t)

    def test_observer_receipt_mutation_not_hidden_by_unchanged_dag_cut(self):
        s=SourceHarness(self.c);x=s.x;a=s.adapter();g=x.guard(capture_current=a.bind_capture(x.world,x.env,x.inputs));t=x.issue(g)
        # Even if the fixture oracle authenticates a newly captured observer
        # receipt, it is not the previous one-use admission. DAGSource stays
        # the same deliberately, to exercise the full association batch fence.
        r=replace(s.batch.rows[0],observed_event_receipt='e'*64)
        s.ledger[r.fact.id]=r;s.batch=replace(s.batch,rows=(r,)+s.batch.rows[1:])
        with self.assertRaises(ValueError):g.consume(t)


    def test_live_requires_selected_lane_before_legacy_event_auth(self):
        from .live_cut_guard import LIVE,FIXTURE
        from .selected_acquisition_lane import SelectedAcquisition,SelectedLane
        s=SourceHarness(self.c);b=s.batch;r=b.rows[0];page=next(p for p in s.x.bank.pages if p.event==r.acquisition_event.key);e=r.acquisition_event
        # A detached fixture receipt cannot enter LIVE by switching batch
        # origin, even if its Event and current Page otherwise match.
        lane=SelectedLane(e.tick,e.zone,'source','object',0,'a'*64,'b'*64,'b'*64,0.,None)
        receipt=SelectedAcquisition(FIXTURE,b.authority,b.clock,b.owner,b.bank,0,0,'c'*64,True,e.source,e,lane,('d'*64,)*3,(e.spikes,e.mesh_tags),e.energy,page.key,page.revision,page.fingerprint,page.event,r.observed_event_receipt)
        controls=((None,None,'independent selected acquisition lane authority'),
                  (None,lambda *a:True,'receipt for every leaf'),
                  (object(),lambda *a:True,'origin/authority mismatch'),
                  (receipt,lambda *a:True,'origin/authority mismatch'))
        for claimed,auth,msg in controls:
            s.batch=replace(b,origin=LIVE,rows=(replace(r,selected_acquisition=claimed),)+b.rows[1:])
            with self.assertRaisesRegex(ValueError,msg):s.admit(s.adapter(authenticate_selected=auth))
        # Test strict per-leaf selected-lane gate in FIXTURE without
        # pretending generated capture values came from real observation.
        old=replace(receipt,lane=replace(lane,record='old-page',old_page=('old-page',0,'e'*64,'old-event','f'*64)))
        s.batch=replace(b,rows=(replace(r,selected_acquisition=old),)+b.rows[1:])
        with self.assertRaisesRegex(ValueError,'existing Page'):
            s.admit(s.adapter(authenticate_selected=lambda *a:True))
        self.assertEqual(s.calls,0)
