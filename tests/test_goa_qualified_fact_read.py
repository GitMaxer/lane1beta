"""Actual HKB KnowledgeBody/Memory/QualifiedPacket and NKB page crosswalk.

The corpus is generated synthetic observational evidence, not native physical
acquisition. Existing carrier compiler is used; no duplicate source authority.
"""
from dataclasses import replace
import unittest
from types import SimpleNamespace
import numpy as np
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES,Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_goa_read import NativeGOARead,IdentityReadProvider
from experiments.knowledge_core_unification.hkb.bound_world import world,record,read_packet
from experiments.knowledge_core_unification.hkb.contract import Query
from experiments.knowledge_core_unification.hkb.superposition import Memory,address
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.goa_native_read.fact_crosswalk import QualifiedFactGOA,SourcePageBinding


class Owner:
    def __init__(self):
        self.chemistry=SimpleNamespace(tick=12,phase='awake',zone_atp=np.ones(2,dtype=np.float32),
            zone_ado=np.zeros(2,dtype=np.float32),s=SimpleNamespace(ach=.4,ne=.8,da=.3,ht=.6))
        self.moe_cortex=SimpleNamespace(n_columns=2,global_clock_tick=12,_last_col_spikes={0:np.array([0,1]),1:np.array([0,0])})


def write(bank,key,h,tick,zone):
    activation=bank.plan(h,[1.,1.],[0.,0.],[.5]*4,2)
    return bank.acquire(key,h,activation,Event(h.fingerprint,tick,zone,1,1,.9,True))


class Fixture:
    def __init__(self,width=256):
        self.world=world(14431,n=3);self.memory=Memory.acquire(self.world.body,('sense',),width=width,seed=1749)
        self.owner=Owner();self.bank=NativeKnowledgeCore(2,Layout(width=width))
        keys=tuple(address(Query.parse(self.world.queries[k])) for k in sorted(self.world.queries))
        self.packets=tuple(QualifiedPacket.issue(self.memory,key) for key in keys)
        for i,q in enumerate(self.packets):
            h,_=carrier(self.memory,q.address,self.bank.layout)
            assert write(self.bank,'page-'+str(i),h,i+1,i%2)
        self.view=CoordinateView(self.owner,self.bank)
        self.selected=tuple(self.view.address('page-'+str(i),r) for i,r in enumerate(ROLES));self.lease=self.view.compose(*self.selected)
        self.reader=NativeGOARead(self.owner,self.bank,self.view)
        self.bindings=tuple(SourcePageBinding(a,q.address,q.packet.source_pin,q.packet.h_sha,q.owner) for a,q in zip(self.selected,self.packets,strict=True))
        self.bridge=QualifiedFactGOA(self.reader,self.memory,self.bindings);self.provider=IdentityReadProvider()
        self.kw=dict(lease=self.lease,selected=self.selected,packets=self.packets,provider=self.provider,role_demand=dict.fromkeys(ROLES,1.),max_budget=2)
    def run(self,**changes):return self.bridge.read(**(self.kw|changes))
    def current(self,r):return self.bridge.current(r,lease=self.lease,selected=self.selected,packets=self.packets,provider=self.provider)


class QualifiedFactRead(unittest.TestCase):
    def test_exact_fact_owner_and_mixed_page_read_256_512_no_write(self):
        for width in (256,512):
            with self.subTest(width=width):
                f=Fixture(width); before=f.bank.fingerprint();source=f.world.body.dumps();generation=f.memory.generation
                r=f.run();self.assertEqual(r.candidate.proposal.status,'candidate');self.assertEqual(len(r.facts),3)
                self.assertEqual(tuple(x.role for x in r.facts),ROLES)
                self.assertEqual(tuple(x.source_address for x in r.facts),tuple(q.address for q in f.packets))
                self.assertEqual(tuple(x.source_pin for x in r.facts),tuple(q.packet.source_pin for q in f.packets))
                self.assertEqual(tuple(x.carrier_sha for x in r.facts),tuple(x.event_source for x in r.candidate.request.references))
                self.assertTrue(all(len({p[2] for p in x.actual_source_pins})>=2 for x in r.facts))
                self.assertTrue(f.current(r));self.assertFalse(r.execution_permitted or r.physical_delivery or r.factual_inference_permitted)
                self.assertEqual(before,f.bank.fingerprint());self.assertEqual(source,f.world.body.dumps());self.assertEqual(generation,f.memory.generation)

    def test_wrong_current_fact_even_when_other_page_exists(self):
        f=Fixture();q=(f.packets[1],f.packets[1],f.packets[2])
        with self.assertRaisesRegex(ValueError,'selected factual source'):f.run(packets=q)
        other=tuple(replace(b,source_address=x.address,source_pin=x.packet.source_pin,packet_sha=x.packet.h_sha,owner_namespace=x.owner)
                    for b,x in zip(f.bindings,q,strict=True))
        b=QualifiedFactGOA(f.reader,f.memory,other)
        with self.assertRaisesRegex(ValueError,'carrier'):b.read(**(f.kw|dict(packets=q)))

    def test_stale_external_fact_revoke_revision_and_forged_receipt(self):
        f=Fixture();r=f.run();self.assertFalse(f.current(replace(r)))
        f.world.body.revoke(f.world.receipts[f.packets[0].address[5]][0])
        self.assertFalse(f.current(r))
        with self.assertRaisesRegex(ValueError,'stale factual'):f.run()
        f=Fixture();r=f.run();who=f.packets[0].address[5]
        state=f.world.states[who];record(f.world.body,'obs-'+who,who,{k:tuple(v[i] for i in (1,2,0)) for k,v in state.items()},revision=1)
        self.assertFalse(f.current(r));m2=f.memory.refresh();p2=QualifiedPacket.issue(m2,f.packets[0].address)
        with self.assertRaisesRegex(ValueError,'selected factual source|stale factual|carrier'):f.run(packets=(p2,*f.packets[1:]))

    def test_provider_retraction_during_read_prevents_receipt(self):
        f=Fixture()
        class Drift(IdentityReadProvider):
            def evaluate(self,q):
                f.world.body.revoke(f.world.receipts[f.packets[0].address[5]][0]);return super().evaluate(q)
        with self.assertRaisesRegex(ValueError,'stale factual'):f.run(provider=Drift())

if __name__=='__main__':unittest.main()
