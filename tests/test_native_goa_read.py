"""Current NKB owner-interface regression. Synthetic events are not physical proof."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np

from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, HarmonicCode, Layout, Event, ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_goa_read import (NativeGOARead,IdentityReadProvider,ProviderIdentity,GOAProposal,
                                              RoleCandidate,PairCandidate,capture_owner_read_state)


class Owner:
    def __init__(self):
        self.chemistry=SimpleNamespace(tick=12,phase='awake',zone_atp=np.ones(2,dtype=np.float32),
            zone_ado=np.zeros(2,dtype=np.float32),s=SimpleNamespace(ach=.4,ne=.8,da=.3,ht=.6))
        self.moe_cortex=SimpleNamespace(n_columns=2,global_clock_tick=12,_last_col_spikes={0:np.array([0,1]),1:np.array([0,0])})


def code(bank, seed):
    rng=np.random.default_rng(seed)
    return HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles])


def write(bank,key,h,tick,zone=0,role=None,revision=None):
    a=bank.plan(h,[1.,1.],[0.,0.],[.5]*4,2)
    return bank.acquire(key,h,a,Event(h.fingerprint,tick,zone,1,1,.9,True),role=role,expected_revision=revision)


class Fixture:
    def __init__(self,width=256):
        self.owner=Owner();self.bank=NativeKnowledgeCore(2,Layout(width=width))
        assert write(self.bank,'a',code(self.bank,1),1,0)
        assert write(self.bank,'b',code(self.bank,2),2,1)
        assert write(self.bank,'c',code(self.bank,3),3,0)
        self.view=CoordinateView(self.owner,self.bank)
        self.rows=tuple(self.view.address(k,r) for k,r in zip(('a','b','c'),ROLES,strict=True))
        self.lease=self.view.compose(*self.rows)
        self.read=NativeGOARead(self.owner,self.bank,self.view)
        self.provider=IdentityReadProvider();self.kw=dict(lease=self.lease,selected=self.rows,provider=self.provider,
                role_demand=dict.fromkeys(ROLES,1.),max_budget=2)

    def run(self,**changes):return self.read.read(**(self.kw|changes))


class NativeGOAReadTests(unittest.TestCase):
    def test_exact_current_mixed_lease_two_widths_no_write(self):
        for width in (256,512):
            with self.subTest(width=width):
                f=Fixture(width); before=f.bank.fingerprint(); snapshot=capture_owner_read_state(f.owner,2)
                r=f.run();self.assertEqual(r.proposal.status,'candidate');self.assertEqual(r.request.active_roles,ROLES)
                self.assertEqual(r.request.active_pairs,(0,1,2));self.assertEqual(r.request.owner_state,snapshot)
                self.assertEqual(tuple(p.key for p in r.request.references),('a','b','c'))
                self.assertEqual(tuple(p.event_tick for p in r.request.references),(1,2,3))
                self.assertEqual(tuple(p.zone for p in r.request.references),(0,1,0))
                self.assertTrue(all(not v.values.flags.writeable for v in r.proposal.coordinates+r.proposal.interactions))
                for i,p in enumerate(r.proposal.coordinates):np.testing.assert_array_equal(p.values,f.lease.h.fields[i])
                for x in r.proposal.interactions:
                    from ziwago.memory.native_knowledge_core import PAIRS
                    a,b=PAIRS[x.pair_index]
                    np.testing.assert_array_equal(x.values,f.bank.operator.pair(f.lease.h.fields[a],f.lease.h.fields[b],x.pair_index))
                self.assertTrue(f.read.current(r,lease=f.lease,selected=f.rows,provider=f.provider))
                self.assertFalse(r.physical_delivery or r.execution_permitted or r.native_utility_qualified or r.factual_inference_permitted)
                self.assertEqual(f.bank.fingerprint(),before);self.assertEqual(capture_owner_read_state(f.owner,2),snapshot)

    def test_wrong_live_selection_and_foreign_lease_refused(self):
        f=Fixture();other=tuple(f.view.address('a',r) for r in ROLES);lease=f.view.compose(*other)
        with self.assertRaisesRegex(ValueError,'selected'):f.run(lease=lease)
        with self.assertRaisesRegex(ValueError,'selected'):f.run(selected=other)
        fresh=Fixture()
        with self.assertRaises(ValueError):f.run(lease=fresh.lease,selected=fresh.rows)
        self.assertNotEqual(f.lease.lineage,lease.lineage)

    def test_current_expires_after_bank_revision_or_context_or_clock(self):
        for scenario in ('bank','context','clock','chemistry'):
            with self.subTest(scenario=scenario):
                f=Fixture();r=f.run()
                if scenario=='bank':assert write(f.bank,'d',code(f.bank,4),4)
                elif scenario=='context':f.view.remember_context(f.rows[2],13)
                elif scenario=='clock':f.owner.chemistry.tick+=1;f.owner.moe_cortex.global_clock_tick+=1
                else:f.owner.chemistry.zone_ado[1]=.5
                self.assertFalse(f.read.current(r,lease=f.lease,selected=f.rows,provider=f.provider))
                if scenario in ('bank','context'):
                    with self.assertRaises(ValueError):f.run()

    def test_event_metadata_is_consistency_not_fact(self):
        f=Fixture(); state=f.bank.state();state['pages'][0]['event']='1:0:'+'a'*64
        b=NativeKnowledgeCore.from_state(state);v=CoordinateView(Owner(),b)
        rows=tuple(v.address(k,r) for k,r in zip(('a','b','c'),ROLES,strict=True));l=v.compose(*rows)
        read=NativeGOARead(v._owner,b,v);before=b.fingerprint()
        with self.assertRaisesRegex(ValueError,'event'):read.read(l,selected=rows,provider=f.provider,
             role_demand=dict.fromkeys(ROLES,1.),max_budget=2)
        self.assertEqual(b.fingerprint(),before)

    def test_dormant_role_not_given_candidate_authority_and_zero_work(self):
        f=Fixture(); f.owner.chemistry.zone_atp[1]=0.; r=f.run()
        self.assertEqual(r.request.active_roles,('object','context'))
        self.assertEqual(r.request.active_pairs,(1,))
        class Extra(IdentityReadProvider):
            def evaluate(self,q):return GOAProposal(q.request_sha,self.identity,'candidate',(RoleCandidate('relation',q.fields[1]),))
        with self.assertRaisesRegex(ValueError,'deferred'):f.run(provider=Extra())
        class Uncalled(IdentityReadProvider):
            def evaluate(self,q):raise AssertionError('no provider when no active read')
        f.owner.chemistry.zone_atp[:]=0
        r=f.run(provider=Uncalled());self.assertEqual(r.proposal.status,'abstained');self.assertEqual(r.request.candidate_pairs,())
        f.owner.chemistry.zone_atp[:]=1;f.owner.chemistry.phase='sleep'
        self.assertEqual(f.run(provider=Uncalled()).proposal.status,'abstained')

    def test_bounded_provider_generation_wrong_pin_and_unknown_output(self):
        f=Fixture();r=f.run()
        for mutation in ('wrong-pin','wrong-provider','nonfinite','duplicate','overshape','wrong-pair','bad-status','abstain-data'):
            with self.subTest(mutation=mutation):
                class Bad(IdentityReadProvider):
                    def evaluate(self,q):
                        p=super().evaluate(q)
                        if mutation=='wrong-pin':return replace(p,request_sha='f'*64)
                        if mutation=='wrong-provider':return replace(p,provider=ProviderIdentity('other','f'*64))
                        if mutation=='nonfinite':return replace(p,coordinates=(RoleCandidate('object',np.full(q.widths[0],np.nan)),))
                        if mutation=='duplicate':return replace(p,coordinates=(p.coordinates[0],p.coordinates[0]))
                        if mutation=='overshape':return replace(p,coordinates=(RoleCandidate('object',np.zeros(q.widths[0]+1)),))
                        if mutation=='wrong-pair':return replace(p,interactions=(PairCandidate(3,np.ones(64)),))
                        if mutation=='bad-status':return replace(p,status='authorized')
                        return replace(p,status='abstained')
                with self.assertRaises(ValueError):f.run(provider=Bad())
        self.assertFalse(f.read.current(replace(r),lease=f.lease,selected=f.rows,provider=f.provider))
        f.provider.identity=ProviderIdentity('native-page-pairs','e'*64)
        self.assertFalse(f.read.current(r,lease=f.lease,selected=f.rows,provider=f.provider))

    def test_provider_owned_payload_and_mutating_boundary_refusal(self):
        f=Fixture();holder={}
        class Clean(IdentityReadProvider):
            def evaluate(self,q):
                with self.assert_immutable(q):pass
                v=q.fields[0].copy();holder['raw']=v
                return GOAProposal(q.request_sha,self.identity,'candidate',(RoleCandidate('object',v),))
            def assert_immutable(self,q):
                from contextlib import contextmanager
                @contextmanager
                def check():
                    with self_case.assertRaises(ValueError):q.fields[0].setflags(write=True)
                    yield
                return check()
        self_case=self
        r=f.run(provider=Clean());x=r.proposal.coordinates[0].values.copy();holder['raw'][:]=5
        np.testing.assert_array_equal(r.proposal.coordinates[0].values,x)
        class Drift(IdentityReadProvider):
            def evaluate(self,q):
                f.owner.chemistry.tick+=1;f.owner.moe_cortex.global_clock_tick+=1
                return super().evaluate(q)
        with self.assertRaisesRegex(ValueError,'boundary changed'):f.run(provider=Drift())
        # The fence detects arbitrary local mutation but does not roll someone else's native state back.
        self.assertFalse(f.read.current(r,lease=f.lease,selected=f.rows,provider=f.provider))

    def test_float64_goa_precision_and_budget_request_are_bound(self):
        f=Fixture()
        class Precise(IdentityReadProvider):
            def evaluate(self,q):
                coords=q.fields[0].astype(np.float64);coords[0]+=1e-10
                return GOAProposal(q.request_sha,self.identity,'candidate',(RoleCandidate('object',coords),))
        r=f.run(provider=Precise());self.assertEqual(r.proposal.coordinates[0].values.dtype,np.dtype('<f8'))
        self.assertNotEqual(r.proposal.coordinates[0].values[0],float(r.request.fields[0][0]))
        self.assertTrue(f.read.current(r,lease=f.lease,selected=f.rows,provider=Precise()))
        other=f.run(provider=Precise(),coverage=.99)
        self.assertNotEqual(r.request.request_sha,other.request.request_sha)
        self.assertEqual(r.request.requested_coverage,1.)
        self.assertEqual(other.request.requested_coverage,.99)

    def test_future_event_refused_before_provider(self):
        f=Fixture();f.owner.chemistry.tick=f.owner.moe_cortex.global_clock_tick=1
        with self.assertRaisesRegex(ValueError,'ahead of physical owner'):f.run()

    def test_actual_flat_owner_read_boundary_without_physical_tick(self):
        try:
            import torch
            from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
            from ziwago.organism.physiology import OrganismPhysiology
            from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
        except ModuleNotFoundError as ex:
            self.skipTest(f'optional exact Flat dependency: {ex.name}')
        owner=ZiwagoPureSynapticDialogueOrganismV14.__new__(ZiwagoPureSynapticDialogueOrganismV14)
        owner.moe_cortex=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=64,seed=887,collect_telemetry=True)
        owner.chemistry=OrganismPhysiology(2)
        bank=NativeKnowledgeCore(2);h=code(bank,19)
        # Fixture page only. This smoke exercises actual Flat/Cortex/chemistry
        # read boundary, not a measured physical acquisition or generation.
        self.assertTrue(write(bank,'fixture',h,0))
        view=CoordinateView(owner,bank);sel=tuple(view.address('fixture',r) for r in ROLES);lease=view.compose(*sel)
        read=NativeGOARead(owner,bank,view);provider=IdentityReadProvider();pin=bank.fingerprint()
        rng=torch.random.get_rng_state().clone();before=capture_owner_read_state(owner,2)
        w=tuple(c.w_ff.w_slow.detach().clone() for c in owner.moe_cortex.columns)
        receipt=read.read(lease,selected=sel,provider=provider,role_demand=dict.fromkeys(ROLES,1.),max_budget=2)
        self.assertTrue(read.current(receipt,lease=lease,selected=sel,provider=provider))
        self.assertEqual(receipt.request.owner_state,before);self.assertEqual(capture_owner_read_state(owner,2),before)
        self.assertEqual(bank.fingerprint(),pin);self.assertEqual(owner.chemistry.tick,0);self.assertEqual(owner.moe_cortex.global_clock_tick,0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
        self.assertTrue(all(torch.equal(c.w_ff.w_slow,v) for c,v in zip(owner.moe_cortex.columns,w,strict=True)))
        self.assertFalse(receipt.execution_permitted or receipt.physical_delivery)

    def test_stock_afferent_no_session_unchanged(self):
        from ziwago.memory.native_knowledge_port import local_afferent
        f=Fixture();x=object();self.assertIs(local_afferent(f.owner.moe_cortex,0,x,1),x)
        f.run();self.assertIs(local_afferent(f.owner.moe_cortex,0,x,1),x)

if __name__=='__main__':unittest.main()
