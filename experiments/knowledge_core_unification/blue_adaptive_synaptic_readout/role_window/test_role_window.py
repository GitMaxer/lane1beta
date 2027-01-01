"""Contract-only tests: synthetic pages/frames here are not physical evidence."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch

from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView,plan_role_read
from ziwago.memory.native_role_resonance import role_session,PhaseGOA
from role_window import RoleProtocol
from physical_window_extension import bits,PhysicalFrame,PrefixReceipt,Delivery

class Owner:
    def __init__(self,energy=(1.,1.)):
        self.moe_cortex=SimpleNamespace(n_columns=2,columns=[],_last_col_spikes={})
        self.chemistry=SimpleNamespace(tick=10,zone_atp=torch.tensor(energy),zone_ado=torch.zeros(2),
            s=SimpleNamespace(ach=.5,ne=.5,da=.5,ht=.5),phase='awake')

def code(bank,seed):
    r=np.random.default_rng(seed)
    return HarmonicCode.from_fields(bank.layout,[r.normal(size=n) for n in bank.layout.roles])

def fixture(energy=(1.,1.)):
    bank=NativeKnowledgeCore(2);owner=Owner(energy)
    for i in range(2):
        h=code(bank,i+11);p=bank.plan(h,[1.,1.],[0.,0.],[.5]*4,2)
        assert bank.acquire(str(i),h,p,Event(h.fingerprint,i+1,i,1,1,.9,True))
    view=CoordinateView(owner,bank)
    lease=view.compose(view.address('0','object'),view.address('1','relation'),view.address('0','context'))
    return owner,bank,view,lease

def build_prefix(f,rows=()):
    # Synthetic for pure schedule tests only. Actual native tests are separate.
    frames=tuple(PhysicalFrame(t,(0,1),bits(torch.zeros(2,1,4)),None,None,None,bits(torch.ones(2)),None,None) for t in (11,12))
    return PrefixReceipt(id(f.owner),f.admission.position,f.admission.start,12,f.admission.input_source,
        f.admission.bank,f.admission.revision,f.admission.ca3,(),frames,tuple(rows))

def synthetic_delivery(l,z,t,source):
    a=bits(torch.ones(1,64));b=bits(torch.ones(1,64)+.001)
    return Delivery(t,z,l.record,l.kind,l.index,source,bits(l.values),l.weight,l.weight,
        float(np.linalg.norm(l.values)),a,b,b,1.,.05,.05,.9)

class Contracts(unittest.TestCase):
    def open(self,owner,bank,view,lease):
        return role_session(owner,bank,view=view,lease=lease,budget=2,record_dendrites=False)

    def test_exact_sources_and_no_metadata_mutation(self):
        o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                original=w.readout
                f=p.admit(o,w);a=f.admission
                self.assertEqual(a.input_source,l.h.fingerprint)
                self.assertEqual(a.activation_source,l.h.fingerprint)
                self.assertEqual([x.address.role for x in a.routes],list(ROLES))
                self.assertEqual(p.resonance_rows(f,w),())
                self.assertIs(w.readout,original)
                self.assertEqual({x.address.record for x in a.routes},{'0','1'})
                self.assertTrue(all(x.original_weight>0 for x in a.routes))
                p.guard(f,o,w)

    def test_distinct_source_and_wrong_activation_refuse(self):
        o,b,v,l=fixture()
        with self.assertRaises(ValueError):RoleProtocol(o,b,v,l,b.pages[0].code)
        p=RoleProtocol(o,b,v,l,l.h)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                w.plan=replace(w.plan,source=b.pages[0].code.fingerprint)
                with self.assertRaises(ValueError):p.admit(o,w)

    def test_deferred_inactive_role_and_no_fallback(self):
        o,b,v,l=fixture((1.,0.));p=RoleProtocol(o,b,v,l,l.h)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                f=p.admit(o,w)
                self.assertEqual(tuple(a.role for a in f.admission.deferred),('relation',))
                self.assertEqual(set(w.by_zone),{0})
                pre=build_prefix(f)
                inv=p.schedule(f,w.by_zone,pre,'unread_first',8)
                self.assertEqual(set(inv),{0})
                self.assertEqual({x.record for x in inv[0]},{'0'})

    def test_epoch_revocation_after_prefix(self):
        o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
        with self.assertRaises(ValueError):
            with self.open(o,b,v,l):
                with port.knowledge_window(o,torch.ones(64),0) as w:
                    f=p.admit(o,w);pre=build_prefix(f)
                    v.remember_context(l.addresses[-1],20)
                    p.schedule(f,w.by_zone,pre,'unread_first',8)

    def test_bank_revision_between_waves_refusal(self):
        o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
        with self.assertRaises(ValueError):
            with self.open(o,b,v,l):
                with port.knowledge_window(o,torch.ones(64),0) as w:
                    f=p.admit(o,w);pre=build_prefix(f)
                    code_new=code(b,99)
                    a=b.plan(code_new,[1.,1.],[0.,0.],[.5]*4,2)
                    assert b.acquire('new',code_new,a,Event(code_new.fingerprint,20,1,1,1,.9,True))
                    p.schedule(f,w.by_zone,pre,'unread_first',8)

    def test_original_weight_and_route_identity_refusal(self):
        o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                f=p.admit(o,w);before=w.by_zone
                z=next(z for z,g in before.items() if g);ls=before[z]
                w.by_zone=dict(before);w.by_zone[z]=(replace(ls[0],weight=ls[0].weight/2),)+ls[1:]
                with self.assertRaises(ValueError):p.guard(f,o,w)
                w.by_zone=before
                p.guard(f,o,w)

    def test_new_source_fallback_refused(self):
        o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                f=p.admit(o,w);before=w.by_zone
                z=next(z for z,g in before.items() if g);ls=before[z]
                w.by_zone=dict(before);w.by_zone[z]=(replace(ls[0],record='source'),)+ls[1:]
                with self.assertRaises(ValueError):p.guard(f,o,w)

    def test_phase_after_first_real_slot_only_uses_authorized_objects_fixture(self):
        o,b,v,l=fixture();fit=PhaseGOA.fit([(0,'object',.1,1.,1.),(0,'context',.1,2.,1.)])
        p=RoleProtocol(o,b,v,l,l.h,phase=fit)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                f=p.admit(o,w);before=w.by_zone
                slot=before[0][0];d=synthetic_delivery(slot,0,11,l.h.fingerprint);pre=build_prefix(f,[d])
                after=p.schedule(f,before,pre,'unread_first',8)
                self.assertEqual({z:sorted(map(id,g)) for z,g in before.items()},{z:sorted(map(id,g)) for z,g in after.items()})
                w.by_zone=after;p.guard(f,o,w)

    def test_diagnostic_callback_once_and_not_schedule_input(self):
        o,b,v,l=fixture();calls=[]
        def pure(a,p):
            calls.append((a.lineage,p.boundary))
            return {'wanted_action':'force_zone_99','value':[1.0,2.0]}
        protocol=RoleProtocol(o,b,v,l,l.h,prefix_observer=pure)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                f=protocol.admit(o,w);pre=build_prefix(f);before=w.by_zone
                result=protocol.schedule(f,before,pre,'observe',8)
                self.assertIs(result,before)
                self.assertEqual(len(calls),1)
                self.assertIn(b'force_zone_99',protocol._diagnostic)
                with self.assertRaises(RuntimeError):protocol.schedule(f,before,pre,'observe',8)

    def test_diagnostic_callback_drift_refused(self):
        o,b,v,l=fixture();holder={}
        def hostile(a,p):
            holder['w'].plan=replace(holder['w'].plan)
            return {}
        protocol=RoleProtocol(o,b,v,l,l.h,prefix_observer=hostile)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                holder['w']=w;f=protocol.admit(o,w);pre=build_prefix(f)
                with self.assertRaises(ValueError):protocol.schedule(f,w.by_zone,pre,'observe',8)

    def test_diagnostic_cap_and_finite_json(self):
        for result in ('x'*65536,{'bad':float('nan')}):
            o,b,v,l=fixture()
            protocol=RoleProtocol(o,b,v,l,l.h,prefix_observer=lambda a,p:result)
            with self.open(o,b,v,l):
                with port.knowledge_window(o,torch.ones(64),0) as w:
                    f=protocol.admit(o,w);pre=build_prefix(f)
                    with self.assertRaises(ValueError):protocol.schedule(f,w.by_zone,pre,'observe',8)
    def test_replace_activation_same_values_still_refused(self):
        o,b,v,l=fixture();p=RoleProtocol(o,b,v,l,l.h)
        with self.open(o,b,v,l):
            with port.knowledge_window(o,torch.ones(64),0) as w:
                f=p.admit(o,w);w.plan=replace(w.plan)
                with self.assertRaises(ValueError):p.guard(f,o,w)

if __name__=='__main__':unittest.main()
