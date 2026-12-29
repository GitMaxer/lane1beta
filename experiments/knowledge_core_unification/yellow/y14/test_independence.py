import itertools,unittest
import relational_fact_proposal as lp
import panel as rp
from independence import independent_triples,EvidenceIndex
from test_span import DenseTests
from test_index import query
def add(f,i,raw=None,status='positive',group=None,rival=False):
    g,r,c='Mia','Tom'if rival else'Ada','north';sid=f'{i}'
    raw=raw or f'{g} gave {r} at {c}'.encode();rs=[];cursor=0
    for role,cls,v in (('giver','person',g),('receiver','person',r),('context','place',c)):
        b=v.encode();start=raw.index(b,cursor);cursor=start+len(b)
        x=lp.LiteralOccurrence(rp.SCOPE,sid,0,f'{sid}:{role}',raw,start,cursor,role,cls,v);f.sources.add(x);rs.append(x)
    o=lp.FactObservation(sid,group or f'group-{i}',*rs,status);f.observe(o);return o
class AlgebraTests(unittest.TestCase):
    def test_exhaustive_pair(self):
        universe=tuple(itertools.product(('0','1'),repeat=3));count=0
        for n in range(5):
            for t in itertools.product(universe,repeat=n):
                expected=any(all(x!=y for x,y in zip(a,b))for i,a in enumerate(t)for b in t[i+1:])
                self.assertEqual(independent_triples(t),expected);count+=1
        self.assertEqual(count,4681)
    def test_three_coordinate_traps(self):
        for t in [(('a','1','x'),('b','2','x')),(('a','1','x'),('a','2','y')),(('a','1','x'),('b','1','y'))]:
            self.assertFalse(independent_triples(t))
        self.assertTrue(independent_triples((('a','1','x'),('b','2','y'))))
class FullTests(DenseTests):
    def setUp(self):
        super().setUp();self.idx=EvidenceIndex(self.f)
class CopiedRawTests(unittest.TestCase):
    def test_same_raw_distinct_groups_not_independent(self):
        f=lp.FactSlotRegistry(lp.Registry());qr=lp.Registry()
        for i in range(32):add(f,i)
        q=query(qr,'q','Mia','giver','north');idx=EvidenceIndex(f)
        self.assertEqual(f._qualify(*q),idx.qualify(*q));self.assertEqual(idx.qualify(*q)[0],'INSUFFICIENT')
        with idx.active() as a:
            self.assertIsNone(a.qualify(*q)[1]);o=add(f,32,b'Observation: Mia gave Ada at north')
            st,p=a.qualify(*q);self.assertEqual(st,'QUALIFIED');self.assertTrue(a.current(p,*q));a.sources.revoke(o.context.occurrence_id);self.assertFalse(a.current(p,*q));self.assertEqual(a.qualify(*q)[0],'INSUFFICIENT')
        f.close()
if __name__=='__main__':unittest.main()
