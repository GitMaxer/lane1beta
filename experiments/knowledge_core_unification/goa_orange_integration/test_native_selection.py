import unittest
import numpy as np
from dataclasses import replace
from types import SimpleNamespace
from ..goa_orange_reading.fixtures import make_bank,activation
from ..goa_orange_reading.reading import LocalReadingSession
from ..goa_orange_reading.role_screen import PreparedRoleSession
from .native_selection import select_native_roles
from ziwago.memory.native_knowledge_core import HarmonicCode,Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

class Owner:
    def __init__(self,zones):self.moe_cortex=SimpleNamespace(n_columns=zones,columns=[],_last_col_spikes={})


def fixture(zones=1):
    bank,_=make_bank(n=12,zones=zones);owner=Owner(zones);view=CoordinateView(owner,bank);adapter=NKB2GeometryPort(owner,bank,view)
    pages=bank.pages[:3];code=HarmonicCode.from_fields(bank.layout,[p.code.fields[i]for i,p in enumerate(pages)])
    return adapter,code,tuple(p.key for p in pages)


def role_reads(bank,code,**kw):
    session=LocalReadingSession(bank);a=activation(bank,code)
    return session,tuple(session.read(code,a,active=(i,),threshold=.2,limit=2,**kw)for i in range(3))

class TestNativeSelection(unittest.TestCase):
    def test_exact_mixed_role_current_bank(self):
        a,code,keys=fixture();before=a.bank.fingerprint();s,r=role_reads(a.bank,code)
        selection=select_native_roles(a,s,r)
        self.assertEqual(selection.status,'candidate_only')
        self.assertEqual(tuple(p.key for p in selection.prepared.role_pins),keys)
        self.assertEqual(selection.prepared.source,code.fingerprint)
        self.assertFalse(selection.execution_permitted);self.assertEqual(a.bank.fingerprint(),before)

    def test_prepared_screen_exact_same_authority(self):
        a,code,keys=fixture();s,r=role_reads(a.bank,code)
        ordinary=select_native_roles(a,s,r)
        ps=PreparedRoleSession(a.bank,max_prepared_bytes=len(a.bank.pages)*(64*8+3*4));act=activation(a.bank,code)
        screens=[ps.prepare_role(i,code,act)for i in range(3)]
        screened=tuple(ps.read_screened(p,code,act,threshold=.2,limit=2).receipt for p in screens)
        result=select_native_roles(a,ps,screened)
        self.assertEqual(result.status,ordinary.status);self.assertEqual(result.sources,ordinary.sources)
        self.assertEqual(result.prepared.atlas_digest,ordinary.prepared.atlas_digest)
        self.assertEqual(result.prepared.selection_pin,ordinary.prepared.selection_pin)
        self.assertEqual(result.qualification_calls,1)

    def test_refuse_tie(self):
        a,code,keys=fixture();p=a.bank.pages[0];stock=activation(a.bank,p.code)
        self.assertTrue(a.bank.acquire('a-identical',p.code,stock,Event(p.code.fingerprint,99,0,1,1,.95,True)))
        s,r=role_reads(a.bank,code)
        self.assertEqual(select_native_roles(a,s,r).status,'ambiguous_role_candidate')

    def test_foreign_stale_and_forged(self):
        a,code,_=fixture();other,_,_=fixture();s,r=role_reads(a.bank,code)
        with self.assertRaises(ValueError):select_native_roles(other,s,r)
        with self.assertRaises(ValueError):select_native_roles(a,s,(replace(r[0]),r[1],r[2]))
        with self.assertRaises(ValueError):select_native_roles(a,s,(r[1],r[0],r[2]))
        act=activation(a.bank,code);self.assertTrue(a.bank.learn(act,Event(code.fingerprint,99,0,1,1,.95,True)))
        with self.assertRaises(ValueError):select_native_roles(a,s,r)

    def test_full_activation_pin_refuses_equal_rank_different_features(self):
        a,code,_=fixture();act=activation(a.bank,code);s=LocalReadingSession(a.bank)
        changed=replace(act,features=act.features.copy())
        changed.features[0,0]+=np.float32(.1)
        rr=tuple(s.read(code,act,active=(i,),threshold=.2,limit=2)for i in range(3))
        bad=s.read(code,changed,active=(2,),threshold=.2,limit=2)
        with self.assertRaises(ValueError):select_native_roles(a,s,(rr[0],rr[1],bad))
        with self.assertRaises(ValueError):select_native_roles(a,s,rr,activation=changed)
        self.assertEqual(select_native_roles(a,s,rr,activation=act).status,'candidate_only')

    def test_incomplete_and_inconsistent_query(self):
        a,code,_=fixture(zones=4);s,r=role_reads(a.bank,code,zones=())
        self.assertEqual(select_native_roles(a,s,r).status,'incomplete_role_read')
        s,r=role_reads(a.bank,code)
        other=a.bank.pages[-1].code;act=activation(a.bank,other)
        wrong=s.read(other,act,active=(2,),threshold=.2,limit=2)
        with self.assertRaises(ValueError):select_native_roles(a,s,(r[0],r[1],wrong))

if __name__=='__main__':unittest.main()
