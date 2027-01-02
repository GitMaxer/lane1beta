"""Hypothetical external durable ledger fixture; no real persistence, writes,
native physics or HKB commit. Explicit external consumer ledger controls replay.
"""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from .source_durability import DurableLedgerView,DurableStage,DurableSourceAudit
from .live_cut_guard import FIXTURE,LIVE

TOKEN='a'*64;RES='b'*64;CAP='c'*64;COM='d'*64;PUB='e'*64;REC='f'*64

class FixtureLedger:
    def __init__(self):
        self.authority=object();self.incarnation=object();self.owner=SimpleNamespace(chemistry=SimpleNamespace(tick=7),moe_cortex=SimpleNamespace(global_clock_tick=7))
        self.bank=object();self.clock=object();self.world=object();self.revision=0;self.stages=();self.recovery_allowed=True;self.current=True
    def append(self,kind,**kwargs):
        # external fixture only, NOT verifier-owned ledger implementation.
        self.revision+=1;self.stages+=(DurableStage(self.revision,self.revision,kind,TOKEN,RES,**kwargs),)
    def reserve(self):self.append('reserve')
    def capture(self):self.append('capture',capture_sha=CAP)
    def commit(self):self.append('commit',capture_sha=CAP,commit_sha=COM)
    def publish(self):self.append('publish',capture_sha=CAP,commit_sha=COM,publication_sha=PUB)
    def consume(self):self.append('consume',capture_sha=CAP,commit_sha=COM,publication_sha=PUB,disposition='externally_spent')
    def quarantine(self,**pins):self.append('quarantine',disposition='interrupted',**pins)
    def recover(self,**pins):self.append('recover',recovery_sha=REC,disposition='externally_confirmed',**pins)
    def view(self,token):
        return DurableLedgerView(FIXTURE,self.authority,self.incarnation,self.owner,self.bank,self.clock,self.world,
                                self.revision,self.owner.chemistry.tick,self.revision,token,self.stages)
    def auditor(self,**kwargs):
        opts=dict(authority=self.authority,incarnation=self.incarnation,owner=self.owner,bank=self.bank,clock=self.clock,read_ledger=self.view,
            authenticate_prefix=lambda b:b.same(self.view(TOKEN)),authenticate_recovery=lambda b,s,resume:self.recovery_allowed,
            authenticate_current=lambda b:self.current,allow_fixture=True)
        opts.update(kwargs);return DurableSourceAudit(**opts)
    def audit(self,**kwargs):return self.auditor(**kwargs).audit(TOKEN,self.world)

class TestDurability(unittest.TestCase):
    def assert_no_authority(self,receipt):
        self.assertFalse(receipt.execution_permitted);self.assertFalse(receipt.write_permitted);self.assertFalse(receipt.rollback_permitted);self.assertFalse(receipt.production_association_permitted)
    def test_interruption_after_capture_before_commit_and_after_commit_before_publication(self):
        x=FixtureLedger();x.reserve();r=x.audit();self.assertEqual(r.stage,'reserved');self.assertTrue(r.quarantine_required)
        x.capture();r=x.audit();self.assertEqual(r.stage,'captured');self.assertTrue(r.quarantine_required);self.assertIn('authoritative_hkb_commit',r.missing);self.assertTrue(r.authoritative_hkb_commit_may_exist);self.assert_no_authority(r)
        # Externally quarantined first, then explicit verified recovery.
        x.quarantine(capture_sha=CAP);self.assertEqual(x.audit().stage,'quarantined')
        x.recover(capture_sha=CAP);self.assertEqual(x.audit().stage,'captured')
        x.commit();r=x.audit();self.assertEqual(r.stage,'committed');self.assertTrue(r.quarantine_required);self.assertIn('association_publication',r.missing);self.assert_no_authority(r)
        x.quarantine(capture_sha=CAP,commit_sha=COM);self.assertEqual(x.audit().stage,'quarantined')
        # Separate recovery receipts for each interruption, no repeat recovery ID.
        x.append('recover',capture_sha=CAP,commit_sha=COM,recovery_sha='0'*64,disposition='externally_confirmed')
        self.assertEqual(x.audit().stage,'committed')
        x.publish();r=x.audit();self.assertTrue(r.publication_current);self.assertFalse(r.quarantine_required);self.assert_no_authority(r)
        # Distinct verifier sees external consumption, cannot reauthorize.
        x.consume();r=x.audit();self.assertEqual(r.stage,'consumed');self.assertFalse(r.publication_current);self.assert_no_authority(r)
    def test_adversarial_external_durable_ledger(self):
        controls=('publish-before-commit','commit-before-capture','duplicate-capture','duplicate-commit','duplicate-publication','nonmonotone-seq','nonmonotone-epoch',
                  'foreign-token','foreign-reservation','replace-original-capture','replace-original-commit','same-pin-alias','implicit-rollback',
                  'recover-without-quarantine','unconfirmed-recovery','recovery-callback-refusal','recover-rewrite','repeat-recovery-receipt',
                  'replay-after-consume','replay-after-revoke','revive-published-quarantine','foreign-incarnation','foreign-owner','fixture-live',
                  'prefix-refusal','publication-revoked','commit-cut-aba','native-clock-shift')
        for name in controls:
            with self.subTest(name=name):
                x=FixtureLedger();x.reserve();opts={}
                if name=='publish-before-commit':x.publish()
                elif name=='commit-before-capture':x.commit()
                elif name=='duplicate-capture':x.capture();x.capture()
                elif name=='duplicate-commit':x.capture();x.commit();x.commit()
                elif name=='duplicate-publication':x.capture();x.commit();x.publish();x.publish()
                elif name=='nonmonotone-seq':x.capture();x.stages=(x.stages[0],replace(x.stages[1],seq=1))
                elif name=='nonmonotone-epoch':x.capture();x.stages=(x.stages[0],replace(x.stages[1],epoch=1))
                elif name=='foreign-token':x.capture();x.stages=(x.stages[0],replace(x.stages[1],token='0'*64))
                elif name=='foreign-reservation':x.capture();x.stages=(x.stages[0],replace(x.stages[1],reservation_sha='0'*64))
                elif name=='replace-original-capture':x.capture();x.append('commit',capture_sha='0'*64,commit_sha=COM)
                elif name=='replace-original-commit':x.capture();x.commit();x.append('publish',capture_sha=CAP,commit_sha='0'*64,publication_sha=PUB)
                elif name=='same-pin-alias':x.capture();x.append('commit',capture_sha=CAP,commit_sha=CAP)
                elif name=='implicit-rollback':x.append('rollback')
                elif name=='recover-without-quarantine':x.recover()
                elif name=='unconfirmed-recovery':x.quarantine();x.append('recover',recovery_sha=REC)
                elif name=='recovery-callback-refusal':x.quarantine();x.recover();x.recovery_allowed=False
                elif name=='recover-rewrite':x.capture();x.quarantine(capture_sha=CAP);x.recover(capture_sha='0'*64)
                elif name=='repeat-recovery-receipt':x.quarantine();x.recover();x.quarantine();x.recover()
                elif name=='replay-after-consume':x.capture();x.commit();x.publish();x.consume();x.publish()
                elif name=='replay-after-revoke':x.append('revoke',disposition='external_revocation');x.capture()
                elif name=='revive-published-quarantine':x.capture();x.commit();x.publish();x.quarantine(capture_sha=CAP,commit_sha=COM,publication_sha=PUB);x.recover(capture_sha=CAP,commit_sha=COM,publication_sha=PUB)
                elif name=='foreign-incarnation':opts['incarnation']=object()
                elif name=='foreign-owner':opts['owner']=object()
                elif name=='fixture-live':opts['allow_fixture']=False
                elif name=='prefix-refusal':opts['authenticate_prefix']=lambda *a:False
                elif name=='publication-revoked':x.capture();x.commit();x.publish();x.current=False
                elif name=='commit-cut-aba':
                    v=x.view(TOKEN);snapshots=iter((v,replace(v,current_epoch=v.current_epoch+2,revision=v.revision+2)));opts['read_ledger']=lambda _:next(snapshots);opts['authenticate_prefix']=lambda *a:True
                else:
                    def auth(b):x.owner.chemistry.tick+=1;return True
                    opts['authenticate_prefix']=auth
                with self.assertRaises(ValueError):x.audit(**opts)
