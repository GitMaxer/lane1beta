"""Contract-only synthetic source fixtures, no native physical event claim."""
import json
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np
from interop import (Refusal,EvidenceRef,ultimate_observed,ultimate_proposals,nkb2_plan,
                     exact_module,orange_spatial,purple_envelope,yellow_factual,ORANGE,PURPLE,YELLOW)
from hkb.core import Map,Role,Fact
from hkb.semantic import Query,View,SemanticModel
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView

class Owner:
    def __init__(self,zones):self.moe_cortex=SimpleNamespace(n_columns=zones)

class Tests(unittest.TestCase):
    def assert_no_authority(self,ref):
        self.assertIs(ref.source_authority,False)
        self.assertIs(ref.execution_permitted,False)
        self.assertIs(ref.native_event,False)
        self.assertIs(type(ref.metadata),bytes)

    def test_receipt_permissions_refused(self):
        for k in ('source_authority','execution_permitted','native_event'):
            with self.assertRaises(Refusal):
                EvidenceRef('test','metadata','test','a','b',b'{}',**{k:True})
        with self.assertRaises(Refusal):EvidenceRef('test','metadata','test','a','b',bytearray())

    def world(self):
        entities={**{f's{i}':'person' for i in range(7)},'m':'feature','n':'feature',
                  'x':'target','y':'target'}
        roles=(Role('context','person','feature'),Role('result','person','target'))
        fs=[Fact(f'f{i}','scope',f's{i}','context','m' if i%2==0 else 'n',f'g{i}') for i in range(7)]
        fs.extend(Fact(f't{i}','scope',f's{i}','result','x' if i%2==0 else 'y',f'g{i}') for i in range(4))
        return Map(entities,roles,tuple(fs))

    def test_ultimate_exact_observed_and_no_answer(self):
        w=self.world()
        kw=dict(current_world=w,expected_version=w.version,scope='scope',subject='s0',role='result')
        ref=ultimate_observed(w,**kw);self.assertEqual(ref.kind,'observed_reference');self.assert_no_authority(ref)
        self.assertEqual(json.loads(ref.metadata)['source_keys'],['t0'])
        self.assertNotIn('x',json.loads(ref.metadata).values())
        self.assertEqual(w.version,kw['expected_version'])

    def test_ultimate_foreign_equal_version_and_stale_refused(self):
        w=self.world();cloned=Map.load(w.dump())
        self.assertEqual(w.version,cloned.version);self.assertIsNot(w,cloned)
        kw=dict(current_world=w,expected_version=w.version,scope='scope',subject='s0',role='result')
        with self.assertRaises(Refusal):ultimate_observed(cloned,**kw)
        fresh=w.revise(retract=('t0',))
        with self.assertRaises(Refusal):ultimate_observed(fresh,**{**kw,'current_world':fresh})

    def test_ultimate_missing_and_conflict_refused(self):
        w=self.world()
        kw=dict(current_world=w,expected_version=w.version,scope='scope',subject='s6',role='result')
        with self.assertRaises(Refusal):ultimate_observed(w,**kw)
        f=Fact('other','scope','s0','result','y','different')
        conflicted=w.revise(add=(f,))
        with self.assertRaises(Refusal):ultimate_observed(conflicted,current_world=conflicted,
              expected_version=conflicted.version,scope='scope',subject='s0',role='result')

    def test_ultimate_proposal_recomputed_not_observation(self):
        w=self.world();v=View('result',(('context',),),classes=('x','y'))
        qs=[Query('scope',f's{i}',('x','y')) for i in range(7)]
        training=v.extract(w,qs[:4],training=True)
        cal=v.extract(w,qs[4:6]);held=v.extract(w,qs[6:])
        model=SemanticModel(training)
        qualification=model.calibrate(cal,['x','y'],alpha=.5)
        refs=ultimate_proposals(w,current_world=w,expected_version=w.version,panel=held,
                 model=model,calibration=qualification)
        self.assertEqual(len(refs),1);self.assertNotEqual(refs[0].kind,'observed_geometry')
        self.assert_no_authority(refs[0])
        with self.assertRaises(Refusal):
            ultimate_proposals(w,current_world=w,expected_version=w.version,
                panel=replace(held,records=(('n',),)),model=model,calibration=qualification)

    def setup_nkb(self):
        b=NativeKnowledgeCore(2);h=[]
        for i in range(2):
            rng=np.random.default_rng(411+i)
            z=HarmonicCode.from_fields(b.layout,[rng.normal(size=n) for n in b.layout.roles])
            act=b.plan(z,[1.,1.],[0.,0.],[.5]*4,2)
            self.assertTrue(b.acquire(str(i),z,act,Event(z.fingerprint,i+1,i,1,1,.9,True)))
            h.append(z)
        o=Owner(2);v=CoordinateView(o,b)
        lease=v.compose(v.address('0','object'),v.address('1','relation'),v.address('1','context'))
        act=b.plan(lease.h,[1.,0.],[0.,0.],[.5]*4,2)
        kw=dict(owner=o,bank=b,input_source=lease.h.fingerprint,expected_lineage=lease.lineage,
                expected_revision=lease.bank_revision,expected_epoch=lease.context_epoch)
        return b,o,v,lease,act,kw

    def test_exact_nkb2_active_deferred(self):
        b,o,v,l,a,kw=self.setup_nkb();before=b.fingerprint()
        r=nkb2_plan(v,l,a,**kw);self.assert_no_authority(r);self.assertEqual(r.kind,'role_plan_only')
        metadata=json.loads(r.metadata)
        self.assertEqual([x['address'][0] for x in metadata['active']],['object'])
        self.assertEqual([x[0] for x in metadata['deferred']],['relation','context'])
        self.assertEqual(before,b.fingerprint())

    def test_nkb2_different_activation_source_no_fallback(self):
        b,o,v,l,a,kw=self.setup_nkb()
        old=b.plan(b.pages[0].code,[1.,0.],[0.,0.],[.5]*4,2)
        with self.assertRaises(Refusal):nkb2_plan(v,l,old,**kw)
        with self.assertRaises(Refusal):nkb2_plan(v,l,a,**{**kw,'input_source':old.source})

    def test_nkb2_epoch_stale_and_foreign_owner(self):
        b,o,v,l,a,kw=self.setup_nkb()
        with self.assertRaises(ValueError):nkb2_plan(v,l,a,**{**kw,'owner':Owner(2)})
        v.remember_context(l.addresses[-1],33)
        with self.assertRaises(ValueError):nkb2_plan(v,l,a,**kw)

    def test_unregistered_source_and_unverified_optional_refusal(self):
        with self.assertRaises(Refusal):exact_module('unknown.fake')
        # These verify that malformed metadata or unavailable provider does
        # not become dispatchable, regardless of optional checkout presence.
        with self.assertRaises((ValueError,TypeError)):
            orange_spatial(object(),None,b'SPA1',source_pin='bad',chart_pin='bad',
                           width=64,kind='learned_phase_point',adapter_pin='bad')
        with self.assertRaises((ValueError,TypeError)):
            purple_envelope(b'{}',object(),(),(),(),(),())
        with self.assertRaises((ValueError,TypeError)):
            yellow_factual(object(),object())

if __name__=='__main__':unittest.main()
