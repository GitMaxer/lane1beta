"""Declared fixture refresh ledger. No physical occurrence, HKB revision, or production producer."""
from dataclasses import replace
import unittest
from .test_source_correlation import Fixture as AcquisitionFixture
from .test_nested_handoff import load
from .source_refresh import RefreshReservation,RefreshCommit,SourceRefreshVerifier
from .live_cut_guard import FIXTURE

class RefreshFixture:
    def __init__(self,core,mode='retain_existing',group_kind='same'):
        x=AcquisitionFixture(core);self.x=x;self.b=x.b;self.page=x.page;self.event=x.event
        before=x.world;old=before.records[x.fact.id];self.old=old
        if mode=='retain_existing':
            self.world=before;f=old
        else:
            f=core.Fact('corroborating-fixture-row',old.scope,old.subject,old.role,old.obj,old.source if group_kind=='same' else 'separate-fixture-group')
            self.world=core.Map(dict(before.entities),before.roles,before.facts+(f,))
        self.fact=replace(x.fact,id=f.key,source=f.source,version=self.world.version,scope_version=self.world.scope_versions[f.scope])
        b=x.b;e=x.event;a=x.c.selected
        r=RefreshReservation(FIXTURE,b.authority,b.clock,b.owner,b.bank,before,old,before.version,before.scope_versions[old.scope],
            'a'*64,mode,f.key,f.source,'b'*64,'0:'+str(e.zone)+':'+e.source,0,'1'*64,e.source,1,0,0,a.precommit_bank_sha)
        c=RefreshCommit(r,a,self.world,f,self.world.version,self.world.scope_versions[f.scope],b.law_digest,3,e.tick,'2'*64,r.token,r.token)
        self.r=r;self.c=c;self.cut=(self.world,b.epoch,b.tick)
    def verifier(self,**kwargs):
        b=self.b;opts=dict(authority=b.authority,clock=b.clock,owner=b.owner,bank=b.bank,read_reservation=lambda t:self.r,read_commit=lambda t:self.c,
            authenticate_existing=lambda r,f:r is self.r and f is self.old,authenticate_reservation=lambda r:r is self.r,
            authenticate_capture=lambda r,a,p,token,ep,t:r is self.r and a is self.c.selected and p is self.page and token==r.token and (ep,t)==self.cut[1:],
            authenticate_commit=lambda c,f,w,law:c is self.c and f is self.fact and w is self.world and law==self.b.law_digest,
            current_cut=lambda:self.cut,allow_fixture=True)
        opts.update(kwargs);return SourceRefreshVerifier(**opts)
    def verify(self,v=None,**kwargs):
        opts=dict(reservation=self.r,commit=self.c,expected_fact=self.fact,world=self.world,page=self.page,event=self.event,law_digest=self.b.law_digest)
        opts.update(kwargs);return (v or self.verifier()).verify(**opts)

class TestSourceRefresh(unittest.TestCase):
    def setUp(self):
        self.core=load()
        if self.core is None:self.skipTest('exact HKB core required')
    def test_retained_and_corroborating_fixture_authorities(self):
        for mode,group,status,added in (('retain_existing','same','same_group_refresh',False),('corroborating_row','same','same_group_refresh',True),('corroborating_row','distinct','distinct_external_group_unqualified',True)):
            with self.subTest(mode=mode,group=group):
                x=RefreshFixture(self.core,mode,group);v=x.verifier();result=x.verify(v)
                self.assertEqual(result.group_status,status);self.assertEqual(result.externally_added_corroborating_row,added)
                self.assertEqual(result.new_independent_source_count,0);self.assertFalse(result.new_hkb_fact_written);self.assertFalse(result.execution_permitted);self.assertFalse(result.production_association_permitted)
                self.assertEqual(x.r.before_world is x.world,not added)
                with self.assertRaisesRegex(ValueError,'already consumed'):x.verify(v)
    def test_external_token_registry_refuses_cross_verifier_replay(self):
        x=RefreshFixture(self.core);spent=set()
        # Explicit fixture owner policy; verifier keeps no global token store.
        def reserve(r):
            if r.token in spent:return False
            spent.add(r.token);return True
        x.verify(x.verifier(authenticate_reservation=reserve))
        with self.assertRaisesRegex(ValueError,'reservation refused'):
            x.verify(x.verifier(authenticate_reservation=reserve))
    def test_refresh_adversarial_controls(self):
        controls=('reservation-copy','commit-copy','token-reuse','late-reserve','old-event','old-receipt','old-observation','old-selected-receipt',
                  'capture-before-reserve','commit-before-capture','commit-before-event','future-cut','old-bank','input-changed','old-lane','wrong-new-event',
                  'foreign-owner','foreign-clock','stale-law','map-aba','old-fact-retracted','old-fact-replaced','conflicting-value',
                  'changed-proposition','changed-group','new-row-retain','pre-existing-row-corroboration','old-source-refused','capture-refused','commit-refused',
                  'fixture-live','source-ledger-missing','cut-moved')
        for name in controls:
            with self.subTest(name=name):
                x=RefreshFixture(self.core);r=x.r;c=x.c;e=x.event;kwargs={};opts={}
                if name=='reservation-copy':kwargs['reservation']=replace(r)
                elif name=='commit-copy':kwargs['commit']=replace(c)
                elif name=='token-reuse':c=replace(c,acquisition_token='3'*64)
                elif name=='late-reserve':r=replace(r,tick=e.tick);c=replace(c,reservation=r)
                elif name=='old-event':r=replace(r,old_event_key=e.key);c=replace(c,reservation=r)
                elif name=='old-receipt':c=replace(c,current_source_receipt=r.old_source_receipt)
                elif name=='old-observation':r=replace(r,new_observation_receipt=r.old_source_receipt);c=replace(c,reservation=r)
                elif name=='old-selected-receipt':c=replace(c,selected=replace(c.selected,observed_receipt=r.old_source_receipt))
                elif name=='capture-before-reserve':r=replace(r,epoch=c.selected.epoch);c=replace(c,reservation=r)
                elif name=='commit-before-capture':c=replace(c,epoch=c.selected.epoch)
                elif name=='commit-before-event':c=replace(c,native_tick=e.tick-1)
                elif name=='future-cut':c=replace(c,epoch=x.cut[1]+1)
                elif name=='old-bank':r=replace(r,bank_revision=7);c=replace(c,reservation=r)
                elif name=='input-changed':r=replace(r,input_carrier='3'*64);c=replace(c,reservation=r)
                elif name=='old-lane':c=replace(c,selected=replace(c.selected,lane=replace(c.selected.lane,record='old-page',old_page=('old-page',0,'3'*64,'old-event','4'*64))))
                elif name=='wrong-new-event':kwargs['event']=replace(e)
                elif name=='foreign-owner':r=replace(r,owner=object());c=replace(c,reservation=r)
                elif name=='foreign-clock':r=replace(r,clock=object());c=replace(c,reservation=r)
                elif name=='stale-law':kwargs['law_digest']='3'*64
                elif name=='map-aba':kwargs['world']=self.core.Map(dict(x.world.entities),x.world.roles,x.world.facts)
                elif name in ('old-fact-retracted','old-fact-replaced','conflicting-value'):
                    entities=dict(x.world.entities)
                    facts=tuple(f for f in x.world.facts if f is not x.old) if name=='old-fact-retracted' else tuple(replace(f) if f is x.old and name=='old-fact-replaced' else f for f in x.world.facts)
                    if name=='conflicting-value':
                        roles=x.world.schema;role=roles[x.old.role];self.assertTrue(role.functional)
                        candidates=[k for k,v in x.world.entities.items() if v==role.target and k!=x.old.obj]
                        if not candidates:
                            entities['competing-target-fixture']=role.target;candidates=['competing-target-fixture']
                        facts+= (self.core.Fact('conflicting-fixture-row',x.old.scope,x.old.subject,x.old.role,candidates[0],x.old.source),)
                    w=self.core.Map(entities,x.world.roles,facts);x.world=w;x.cut=(w,*x.cut[1:]);x.fact=replace(x.fact,version=w.version,scope_version=w.scope_versions[x.old.scope]);c=replace(c,world=w,map_version=w.version,scope_version=w.scope_versions[x.old.scope],fact=w.records.get(x.old.key))
                elif name=='changed-proposition':kwargs['expected_fact']=replace(x.fact,object='different')
                elif name=='changed-group':r=replace(r,expected_group='different');c=replace(c,reservation=r)
                elif name=='new-row-retain':
                    x=RefreshFixture(self.core,'corroborating_row','same');r=replace(x.r,intent='retain_existing');c=replace(x.c,reservation=r)
                elif name=='pre-existing-row-corroboration':r=replace(r,intent='corroborating_row');c=replace(c,reservation=r)
                elif name=='old-source-refused':opts['authenticate_existing']=lambda *a:False
                elif name=='capture-refused':opts['authenticate_capture']=lambda *a:False
                elif name=='commit-refused':opts['authenticate_commit']=lambda *a:False
                elif name=='fixture-live':opts['allow_fixture']=False
                elif name=='source-ledger-missing':opts['read_commit']=lambda *a:None
                else:
                    cuts=iter((x.cut,(x.world,x.cut[1]+1,x.cut[2])));opts['current_cut']=lambda:next(cuts)
                x.r=r;x.c=c
                with self.assertRaises(ValueError):x.verify(x.verifier(**opts),**kwargs)
