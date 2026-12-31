import unittest,numpy as np
from dataclasses import replace
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build
from .goal_field_receipt import admit
from .goal_generation_authority import GenerationAuthority
class TestAuthority(unittest.TestCase):
    def test_registration_required_and_generation(self):
        def f(i):
            x=np.zeros((64,6));x[:,i]=1.;return x
        def q(i):
            x=np.zeros(64);x[i]=1.;return x
        rows=[]
        for role in ('state_fit','state_cal'):
            for i,s in enumerate(('a','b')):
                for j in range(3):rows.append(state_source(f'{role}{i}{j}',f'{role}{j}',role,s,f(i),[q(i)]))
        for role in ('transition_fit','transition_cal'):
            for i,j in ((0,1),(1,0)):
                for z in range(3):rows.append(transition_source(f'{role}{i}{j}{z}',f'{role}{z}',role,'ab'[i],'ab'[j],f(i),f(j)))
        rows.append(negative_source('unknown',q(7)));reg=issue_registry('a'*64,rows);rp=reg.digest();owner=build(reg,rows,256,expected_registry=rp);op=owner.digest()
        a=GenerationAuthority(owner,reg,expected_owner=op,expected_registry=rp);p=a.pin();rec=admit(owner,reg,f(0),q(1),expected_owner=op,expected_registry=rp);d=rec.digest()
        self.assertFalse(a.check_installed(rec,f(0),q(1),installed_pin=p,expected_receipt=d))
        self.assertEqual(a.resolve(rec,f(0),q(1),d),rec.field)
        self.assertTrue(a.check_installed(rec,f(0),q(1),installed_pin=p,expected_receipt=d))
        fake=replace(rec,field=tuple([1.]*256));object.__setattr__(fake,'_seal',fake.digest());self.assertFalse(a.check_installed(fake,f(0),q(1),installed_pin=p,expected_receipt=fake.digest()))
        self.assertFalse(a.check_installed(rec,f(1),q(1),installed_pin=p,expected_receipt=d))
        a.revoke('transition_fit010');self.assertFalse(a.check_installed(rec,f(0),q(1),installed_pin=p,expected_receipt=d))
