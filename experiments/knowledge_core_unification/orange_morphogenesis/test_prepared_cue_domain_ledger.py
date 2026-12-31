import unittest,numpy as np
from .paired_physical_embedding import PairEmbedding
from .physical_domain_inventory import build_geometry,empty as inventory,add,revoke
from .cue_domain_ledger import empty,attach,refresh,query,requalify
from .prepared_cue_domain_ledger import CueAuthority
class TestPreparedCueLedger(unittest.TestCase):
    def test_exact_source_lifecycle(self):
        model=PairEmbedding(np.zeros(4),np.ones(4),np.eye(4),np.ones(4));a=np.array([1.,0,0,0]);b=-a
        cal=[(f'c{i}',f'p{i}',a,a) for i in range(3)]+[(f'd{i}',f'q{i}',b,b) for i in range(3)]
        g=build_geometry('a'*64,('fit-record',),('fit-person',),model,4,np.stack((a,b)),cal);gp=g.digest();o=inventory(g,gp)
        for i,z in enumerate([a,a,b,b]):o=add(g,o,f's{i}',f'u{i}',z,z,expected_geometry=gp,expected_owner=o.digest())
        op=o.digest();l=empty(g,o,expected_geometry=gp,expected_owner=op);x=np.eye(64)[0];y=np.eye(64)[1]
        for i in range(4):l=attach(g,o,l,f's{i}',x if i<2 else y,expected_geometry=gp,expected_owner=op,expected_ledger=l.digest())
        kw=dict(expected_geometry=gp,expected_owner=op,expected_ledger=l.digest(),min_support=.5,temp=.1,max_candidates=2)
        auth=CueAuthority(g,o,l,expected_geometry=gp,expected_owner=op,expected_ledger=l.digest());pin=auth.pin();policy=dict(min_support=.5,temp=.1,max_candidates=2)
        q=query(g,o,l,x,**kw);self.assertEqual(auth.query(x,expected_pin=pin,**policy),q);self.assertEqual(q.candidates[0][0],0);self.assertIsNotNone(requalify(g,o,l,q,x,**kw,expected_candidate=q.digest()))
        self.assertIsNone(query(g,o,l,np.eye(64)[2],**kw))
        rev=revoke(g,o,'s0',expected_geometry=gp,expected_owner=op);fresh=refresh(g,o,rev,l,expected_geometry=gp,expected_old=op,expected_new=rev.digest(),expected_ledger=l.digest())
        nk=dict(kw,expected_owner=rev.digest(),expected_ledger=fresh.digest());self.assertIsNone(requalify(g,rev,fresh,q,x,**nk,expected_candidate=q.digest()))
        self.assertNotIn('s0',[v.source for v in fresh.rows])
        with self.assertRaises(ValueError):query(g,rev,l,x,**dict(kw,expected_owner=rev.digest()))
        self.assertEqual(query(g,rev,fresh,y,**nk).candidates[0][0],1)
        p1=auth.revoke("s0",expected_pin=pin);self.assertEqual(auth.query(y,expected_pin=p1,**policy),query(g,rev,fresh,y,**nk));self.assertIsNone(auth.requalify(q,x,expected_pin=pin,expected_candidate=q.digest(),**policy))
