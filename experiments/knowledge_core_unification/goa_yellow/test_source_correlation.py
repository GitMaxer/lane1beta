"""Declared fixture ledger/order; no physical acquisition or HKB production write."""
import unittest
from dataclasses import replace
from .test_source_association import SourceHarness
from .test_nested_handoff import load
from .source_correlation import SourceReservation,SourceCommit,SourceCorrelationVerifier
from .selected_acquisition_lane import SelectedAcquisition,SelectedLane
from .live_cut_guard import FIXTURE,LIVE

class Fixture:
    def __init__(self,core):
        self.s=SourceHarness(core);x=self.s.x;b=self.s.batch;row=b.rows[0];self.world=x.world;self.fact=row.fact;self.event=row.acquisition_event
        p=next(p for p in x.bank.pages if p.event==self.event.key);self.page=p
        # Both Maps are independently declared immutable fixture inputs.
        # Do not call Map.revise or write into production HKB.
        pre=core.Map(dict(self.world.entities),self.world.roles,tuple(f for f in self.world.facts if f.key!=self.fact.id))
        f=self.fact;target=(f.id,f.context,f.subject,f.predicate,f.object,f.source)
        r=SourceReservation(FIXTURE,b.authority,b.clock,b.owner,b.bank,pre,pre.version,pre.scope_versions.get(f.context),'a'*64,'b'*64,target,self.event.source,1,0,0,'c'*64)
        e=self.event;lane=SelectedLane(e.tick,e.zone,'source','object',0,'d'*64,'e'*64,'e'*64,0.,None)
        selected=SelectedAcquisition(FIXTURE,b.authority,b.clock,b.owner,b.bank,2,0,'c'*64,True,e.source,e,lane,('f'*64,)*3,(e.spikes,e.mesh_tags),e.energy,p.key,p.revision,p.fingerprint,p.event,row.observed_event_receipt)
        c=SourceCommit(r,selected,self.world,self.world.records[f.id],self.world.version,self.world.scope_versions[f.context],b.law_digest,3,e.tick,'0'*64,r.token,r.token)
        self.r=r;self.c=c;self.b=b;self.cut=(self.world,b.epoch,b.tick)
    def verifier(self,**kwargs):
        b=self.b;opts=dict(authority=b.authority,clock=b.clock,owner=b.owner,bank=b.bank,read_reservation=lambda t:self.r,read_commit=lambda t:self.c,
            authenticate_reservation=lambda r:r is self.r,authenticate_capture=lambda r,a,p,token,ep,t:r is self.r and a is self.c.selected and p is self.page and token==r.token and (ep,t)==self.cut[1:],
            authenticate_commit=lambda c,f,w,law:c is self.c and f is self.fact and w is self.world and law==self.b.law_digest,
            current_cut=lambda:self.cut,allow_fixture=True)
        opts.update(kwargs);return SourceCorrelationVerifier(**opts)
    def verify(self,v=None,**kwargs):
        opts=dict(reservation=self.r,commit=self.c,expected_fact=self.fact,world=self.world,page=self.page,event=self.event,law_digest=self.b.law_digest)
        opts.update(kwargs);return (v or self.verifier()).verify(**opts)

class TestSourceCorrelation(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def test_exact_fixture_single_use_and_failed_burn(self):
        x=Fixture(self.core);v=x.verifier();got=x.verify(v)
        self.assertFalse(got.production_association_permitted);self.assertFalse(got.execution_permitted);self.assertFalse(got.write_permitted)
        self.assertEqual(got.event_key,x.event.key)
        with self.assertRaisesRegex(ValueError,'already consumed'):x.verify(v)
        v=x.verifier(authenticate_commit=lambda *a:False)
        with self.assertRaises(ValueError):x.verify(v)
        with self.assertRaisesRegex(ValueError,'already consumed'):x.verify(v)
    def test_adversarial_external_transaction_controls(self):
        for label in ('reservation-copy','commit-copy','token-swap','acq-token','commit-token','late-reserve','epoch-order','commit-before-event',
                      'future-commit','bank-revision','bank-sha','input-source','old-lane','event-copy','foreign-authority','foreign-clock',
                      'world-aba','current-cut-shift','stale-law','wrong-fact','same-fact-prior','source-auth-refused','capture-refused','commit-refused',
                      'fixture-live','source-receipt-forge','ledger-missing'):
            with self.subTest(label=label):
                x=Fixture(self.core);r=x.r;c=x.c;e=x.event;kwargs={};opts={}
                # Control-specific ledger changes simulate explicit current
                # external callback responses, NOT actual HKB/native states.
                if label=='reservation-copy':kwargs['reservation']=replace(r)
                elif label=='commit-copy':kwargs['commit']=replace(c)
                elif label=='token-swap':r=replace(r,token='1'*64);c=replace(c,reservation=r)
                elif label=='acq-token':c=replace(c,acquisition_token='1'*64)
                elif label=='commit-token':c=replace(c,commit_token='1'*64)
                elif label=='late-reserve':r=replace(r,tick=e.tick);c=replace(c,reservation=r)
                elif label=='epoch-order':r=replace(r,epoch=c.selected.epoch);c=replace(c,reservation=r)
                elif label=='commit-before-event':c=replace(c,native_tick=e.tick-1)
                elif label=='future-commit':c=replace(c,epoch=x.cut[1]+1)
                elif label=='bank-revision':r=replace(r,bank_revision=7);c=replace(c,reservation=r)
                elif label=='bank-sha':r=replace(r,bank_sha='1'*64);c=replace(c,reservation=r)
                elif label=='input-source':r=replace(r,input_carrier='1'*64);c=replace(c,reservation=r)
                elif label=='old-lane':c=replace(c,selected=replace(c.selected,lane=replace(c.selected.lane,record='old-page',old_page=('old-page',0,'1'*64,'old-event','2'*64))))
                elif label=='event-copy':kwargs['event']=replace(e)
                elif label=='foreign-authority':r=replace(r,authority=object());c=replace(c,reservation=r)
                elif label=='foreign-clock':r=replace(r,clock=object());c=replace(c,reservation=r)
                elif label=='world-aba':kwargs['world']=self.core.Map(dict(x.world.entities),x.world.roles,x.world.facts)
                elif label=='current-cut-shift':
                    cuts=iter((x.cut,(x.world,x.cut[1]+1,x.cut[2])));opts['current_cut']=lambda:next(cuts)
                elif label=='stale-law':kwargs['law_digest']='1'*64
                elif label=='wrong-fact':kwargs['expected_fact']=replace(x.fact,source='other')
                elif label=='same-fact-prior':
                    prior=self.core.Map(dict(x.world.entities),x.world.roles,x.world.facts[:-1])
                    if prior.records.get(x.fact.id) is None:prior=x.world
                    r=replace(r,before_world=prior,before_version=prior.version,before_scope_version=prior.scope_versions.get(x.fact.context));c=replace(c,reservation=r)
                elif label=='source-auth-refused':opts['authenticate_reservation']=lambda *a:False
                elif label=='capture-refused':opts['authenticate_capture']=lambda *a:False
                elif label=='commit-refused':opts['authenticate_commit']=lambda *a:False
                elif label=='fixture-live':opts['allow_fixture']=False
                elif label=='source-receipt-forge':opts['authenticate_commit']=lambda *a:False;c=replace(c,source_receipt='2'*64)
                else:opts['read_commit']=lambda *a:None
                x.r=r;x.c=c
                with self.assertRaises(ValueError):x.verify(x.verifier(**opts),**kwargs)
