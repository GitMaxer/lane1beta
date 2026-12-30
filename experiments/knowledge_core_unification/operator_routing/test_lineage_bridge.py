"""Actual detached UKC witness ingestion + RFC19 router, no native owner."""
import numpy as np
import unittest
from knowledge_core import KnowledgeCore,Cue,Evidence
from witness_fabric import WitnessEvent
from routing_audit import make_fit,one_path
from bridge import SourceBinding
from lineage_bridge import LineageBoundRouting
from lineage_refs import SourceRefLineageReader

class LineageBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame,cls.w,cls.matrices,bank,_,_,_=make_fit(2203)
        cls.bank,cls.h=bank.checkpoint()
        cls.rng=np.random.default_rng(7441)
    def fixture(self,mode='two',strict=False,partner='partner'):
        core=KnowledgeCore(('agent','context','object'))
        for i,k in enumerate(('cue','place',partner)):
            v=np.zeros(64);v[i]=1;core.add_anchor(k,v)
        roles=(('agent','cue'),('context','place'),('object',partner));reader=SourceRefLineageReader(core);ws=[]
        parents=[]
        for i in range(3 if mode=='three' else 2):
            event=Evidence('scope',f's{i}','occ',f'w{i}',f'g{i}',-1,'append',roles)
            if mode=='ancestral':
                prior=reader.observe(Evidence('scope',f'p{i}',f'root{i}',f'pw{i}',f'pg{i}',-1,'append',roles),origins=(f'origin{i}',))
                parents.append(prior);ws.append(reader.observe(event,parents=(prior,)))
            elif mode=='copy' and i:ws.append(reader.observe(event,parents=(ws[0],)))
            else:ws.append(reader.observe(event,origins=(f'origin{i}',)))
        binds=[]
        for role,identity in roles[:2]:
            refs=tuple((f'query-{role}-{i}',f'qg{i}')for i in range(2))
            for e,g in refs:core.observe_cue('scope','query',role,identity,e,g)
            binds.append(SourceBinding(Cue(role,identity,refs,'query'),'occ',tuple(ws)))
        core.query=lambda *a,**k:(_ for _ in ()).throw(AssertionError('forbidden target lookup'))
        core._query=core.query
        route=LineageBoundRouting(core,'scope',('agent','context'),self.bank,bank_digest=self.h,frame_id=self.frame.id,lineage_reader=reader,require_resilient=strict)
        return core,reader,tuple(binds),route,parents
    def panel(self):
        _,a,h,_,x,y=one_path(self.rng,self.w,self.matrices,0);return a,h,x,y
    def issue(self,route,binds,panel):
        a,h,x,y=panel;return route.issue(x,a,h,bindings=binds,tick=1)
    def test_two_independent_source_roots_candidate_only(self):
        _,_,b,m,_=self.fixture();p=self.panel();r=self.issue(m,b,p)
        self.assertFalse(r.authority or r.trace_authority or r.execution_permitted)
        self.assertIs(m.resolve(r),r.prediction)
        closed=m.observe(r,p[3],tick=2);self.assertFalse(closed['trace_authority']);self.assertEqual(len(m._router.history),1)
    def test_copied_groups_refused_before_numeric_candidate(self):
        _,_,b,m,_=self.fixture('copy');p=self.panel()
        with self.assertRaisesRegex(ValueError,'dependent'):self.issue(m,b,p)
        self.assertIsNone(m._pending);self.assertIsNone(m._router.pending);self.assertEqual(m._router.history,[])
    def test_single_origin_loss_policy_two_vs_three(self):
        _,_,b,m,_=self.fixture('two',True);p=self.panel()
        with self.assertRaisesRegex(ValueError,'resilience_failed'):self.issue(m,b,p)
        _,_,b,m,_=self.fixture('three',True);r=self.issue(m,b,p);self.assertFalse(r.trace_authority);m.observe(r,p[3],tick=2)
    def test_stale_ancestor_direct_without_epoch_quarantines_pending(self):
        c,_,b,m,parents=self.fixture('ancestral');p=self.panel();r=self.issue(m,b,p);w=parents[0]
        # Parent changes via actual witness ledger but selected child witnesses
        # are still current. The core epoch path is intentionally bypassed.
        c.witnesses.apply(WitnessEvent('scope','revoke-parent',w.subject,w.witness,w.group,w.rev,'retract'))
        self.assertEqual(c.epochs['scope'],m.epoch)
        with self.assertRaisesRegex(ValueError,'source dependency revoked'):m.observe(r,p[3],tick=2)
        self.assertTrue(m._quarantined);self.assertEqual(m._router.history,[])
    def test_closed_lineage_quarantines_pending(self):
        _,reader,b,m,_=self.fixture();p=self.panel();r=self.issue(m,b,p);reader.close()
        with self.assertRaisesRegex(ValueError,'source dependency revoked'):m.resolve(r)
        self.assertTrue(m._quarantined)
    def test_partner_swap_changes_no_proposal_arithmetic(self):
        _,_,b,m,_=self.fixture(partner='first');_,_,bb,n,_=self.fixture(partner='second');p=self.panel()
        r=self.issue(m,b,p);s=self.issue(n,bb,p)
        self.assertEqual(r.source_digest,s.source_digest);np.testing.assert_array_equal(r.prediction,s.prediction)
    def test_conflicting_current_input_role_cannot_be_cherry_picked(self):
        c,reader,b,m,_=self.fixture();c.add_anchor('rival',np.eye(64)[3]);reader.observe(Evidence('scope','contradiction','occ','w-extra','g-extra',-1,'append',(('agent','rival'),('context','place'),('object','partner'))),origins=('origin-extra',))
        n=LineageBoundRouting(c,'scope',('agent','context'),self.bank,bank_digest=self.h,frame_id=self.frame.id,lineage_reader=reader)
        with self.assertRaisesRegex(ValueError,'conflicting current input-role'):self.issue(n,b,self.panel())
        self.assertIsNone(n._pending);self.assertEqual(n._router.history,[])
    def test_partner_conflict_does_not_infer_target(self):
        c,reader,b,m,_=self.fixture();c.add_anchor('rival',np.eye(64)[3]);reader.observe(Evidence('scope','contradiction','occ','w-extra','g-extra',-1,'append',(('agent','cue'),('context','place'),('object','rival'))),origins=('origin-extra',))
        n=LineageBoundRouting(c,'scope',('agent','context'),self.bank,bank_digest=self.h,frame_id=self.frame.id,lineage_reader=reader)
        p=self.issue(n,b,self.panel());self.assertFalse(p.authority or p.trace_authority)
    def test_direct_contrary_current_input_quarantines_pending(self):
        c,reader,b,m,_=self.fixture();c.add_anchor('rival',np.eye(64)[3]);p=self.panel();ticket=self.issue(m,b,p)
        claims=(('agent',c.anchors.index('rival')),('context',c.anchors.index('place')),('object',c.anchors.index('partner')),('__polarity__',1))
        c.witnesses.apply(WitnessEvent('scope','direct-conflict','occ','w-extra','g-extra',-1,'append',claims));self.assertEqual(c.epochs['scope'],m.epoch)
        with self.assertRaisesRegex(ValueError,'source dependency revoked'):m.observe(ticket,p[3],tick=2)
        self.assertEqual(m._router.history,[]);self.assertTrue(m._quarantined)
if __name__=='__main__':unittest.main()
