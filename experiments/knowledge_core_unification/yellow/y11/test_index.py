import unittest
from dataclasses import replace
import relational_fact_proposal as lp
import panel as rp
from slot_index import SlotIndex

def receipts(reg,sid,fields,revision=0):
    raw=' | '.join(v for _,_,v in fields).encode(); pos=0;rs=[]
    for role,cls,v in fields:
        b=v.encode();start=raw.index(b,pos);pos=start+len(b)
        x=lp.LiteralOccurrence(rp.SCOPE,sid,revision,f'{sid}:{revision}:{role}',raw,start,pos,role,cls,v)
        reg.add(x);rs.append(x)
    return tuple(rs)
def fact(reg,sid,group,g,r,c,status='positive',revision=0):
    rs=receipts(reg.sources,sid,(('giver','person',g),('receiver','person',r),('context','place',c)),revision)
    ob=lp.FactObservation(f'{sid}:{revision}',group,*rs,status);reg.observe(ob);return ob
def query(qr,sid,person,role,place,revision=0):
    a,b=receipts(qr,sid,((role,'person',person),('context','place',place)),revision)
    return qr,a,b,'partner'
class Tests(unittest.TestCase):
    def setUp(self):
        self.f=lp.FactSlotRegistry(lp.Registry());self.q=lp.Registry()
        self.a=fact(self.f,'a','g1','Mia','Ada','north')
        # Actual distinct raw observation texts needed for the real independence check.
        self.b=self.new_fact('b','g2','Mia','Ada','north')
        self.other=self.new_fact('other','g2','Tom','Bob','south')
        self.idx=SlotIndex(self.f);self.forward=query(self.q,'q1','Mia','giver','north');self.inverse=query(self.q,'q2','Ada','receiver','north');self.unknown=query(self.q,'q3','Mia','giver','south')
    def new_fact(self,sid,grp,g,r,c,status='positive',rev=0):
        raw=f"{sid}: {g} -> {r} @ {c}".encode();rs=[];cursor=raw.index(b': ')+2
        for role,cls,v in (('giver','person',g),('receiver','person',r),('context','place',c)):
            b=v.encode();start=raw.index(b,cursor);cursor=start+len(b)
            x=lp.LiteralOccurrence(rp.SCOPE,sid,rev,f'{sid}:{rev}:{role}',raw,start,cursor,role,cls,v);self.f.sources.add(x);rs.append(x)
        o=lp.FactObservation(f'{sid}:{rev}',grp,*rs,status);self.f.observe(o);return o
    def pair(self,q):
        a=self.f._qualify(*q);b=self.idx.qualify(*q);self.assertEqual(a,b);return b
    def tearDown(self):self.f.close()
    def test_exact_known_inverse_unknown(self):
        for q in (self.forward,self.inverse):self.assertEqual(self.pair(q)[0],'QUALIFIED')
        self.assertEqual(self.pair(self.unknown)[0],'UNKNOWN')
        self.assertEqual(self.idx.rebuilds,1)
    def test_new_rival_negative_revoke(self):
        self.assertEqual(self.pair(self.forward)[0],'QUALIFIED')
        c=self.new_fact('c','g3','Mia','Tom','north')
        self.assertEqual(self.pair(self.forward)[0],'CONFLICT')
        self.f.sources.revoke(c.context.occurrence_id);self.assertEqual(self.pair(self.forward)[0],'QUALIFIED')
        d=self.new_fact('d','g4','Mia','Ada','north','negative')
        self.assertEqual(self.pair(self.forward)[0],'CONFLICT')
        self.f.sources.revoke(d.giver.occurrence_id);self.assertEqual(self.pair(self.forward)[0],'QUALIFIED')
        self.assertEqual(self.idx.rebuilds,3)
    def test_current_permit_revoke(self):
        with self.idx.active()as f:
            status,p=f.qualify(*self.forward);self.assertEqual(status,'QUALIFIED');self.assertTrue(f.current(p,*self.forward))
            f.sources.revoke(self.b.context.occurrence_id);self.assertFalse(f.current(p,*self.forward));self.assertEqual(f.qualify(*self.forward)[0],'INSUFFICIENT')
        self.assertNotIn('_qualify',vars(self.f))
    def test_new_revision_invalidates_previous(self):
        self.assertEqual(self.pair(self.forward)[0],'QUALIFIED')
        self.new_fact('b','g2','Mia','Ada','north',rev=1)
        self.assertEqual(self.pair(self.forward)[0],'QUALIFIED')
        self.q.revoke(self.forward[1].occurrence_id);self.assertEqual(self.pair(self.forward)[0],'NO_SOURCE')
    def test_forged_query_copy_refused(self):
        q=(self.forward[0],replace(self.forward[1]),*self.forward[2:])
        self.assertEqual(self.pair(q)[0],'NO_SOURCE')
    def test_epoch_unchanged_structural_replacement_detected(self):
        self.assertEqual(self.pair(self.forward)[0],'QUALIFIED')
        # Deliberate direct private corruption for conservative snapshot test;
        # original current proof still validates exact receipt identity.
        self.f._obs[self.b.annotation_id]=replace(self.b,status='negative')
        self.assertEqual(self.pair(self.forward)[0],'CONFLICT')
        self.assertEqual(self.idx.rebuilds,2)
    def test_nested_scope_and_foreign(self):
        with self.idx.active():
            with self.assertRaises(ValueError):
                with self.idx.active():pass
        self.assertNotIn('_qualify',vars(self.f))
    def test_closed_registry_refused(self):
        self.f.close()
        with self.assertRaises(ValueError):self.idx.qualify(*self.forward)
if __name__=='__main__':unittest.main()
