import dataclasses,hashlib,itertools,json,random,struct,unittest
from collections import Counter
from index import Entity,Relation,Edge,Query,Hierarchical,matches,digest

R=Relation('r','FROM','TO');S=Relation('s','SUPPLIER','TARGET')
D=Relation('r','TO','FROM')
A=Entity('person','a');B=Entity('person','b');C=Entity('person','c');X=Entity('person','x')
B2=Entity('place','b');CON=('day',);TR=('first',)
def e(r,a,b,w='w',c=CON,t=TR):return Edge(w,c,t,r,a,b)
def q(a,b,r=R,s=S,m=None,w='w',c=CON,t=TR):return Query(w,c,t,a,r,s,b,m)
def models(edges):
    for kind,d in [('sparse',0),('hash',0),('hybrid',0),('hfilter',1),('hfilter',8),('hfilter',64),('hfilter',256)]:
        yield Hierarchical(edges,kind,11,d)
def oracle(edges,query):
    return tuple(sorted({a.end for a in edges for b in edges if matches(a,b,query)}))
def rehash_body(body):return body+hashlib.sha256(body).digest()
class TestIndex(unittest.TestCase):
    def assert_exact(self,edges,queries):
        for i in models(edges):
            p=i.pack();restored=Hierarchical.unpack(p,digest(p))
            self.assertEqual(p,restored.pack())
            for x in queries:
                self.assertEqual(i.query(x),oracle(edges,x))
                self.assertEqual(restored.query(x),oracle(edges,x))
    def test_typed_hierarchy_direction_and_ambiguity(self):
        edges={e(R,A,B),e(S,B,C),e(R,A,X),e(S,X,C),
               e(S,B2,C),e(R,A,B2,w='other'),e(D,A,B),e(S,B,A,t=('other',)),e(S,B,A,c=('night',))}
        qs=[q(A,C),q(A,C,m=B2),q(A,C,m=B),q(C,A),q(A,C,r=D),q(A,A),q(A,C,w='other'),q(A,C,t=('other',)),q(A,C,c=('night',))]
        self.assertEqual(oracle(edges,qs[0]),(B,X))
        self.assert_exact(edges,qs)
    def test_conservative_collision_and_missing_middle(self):
        edges={e(R,A,B),e(S,X,C)}
        i=Hierarchical(edges,'hfilter',11,1);s=Counter()
        self.assertEqual(i.query(q(A,C),s),())
        self.assertEqual(s['signature_false_positive_members'],1)
        self.assertEqual(s['signature_disjoint'],0)
        self.assertEqual(i.query(q(A,C,m=B)),())
        self.assert_exact(edges,[q(A,C),q(A,C,m=B),q(A,C,m=X)])
    def test_dense_sparse_and_metadata_grouping(self):
        middles=[Entity('person',f'v{j:03}') for j in range(100)]
        edges={e(R,A,m) for m in middles}|{e(S,m,C) for m in middles[:90]}
        i=Hierarchical(edges,'hybrid')
        self.assertEqual(i.query(q(A,C)),tuple(middles[:90]))
        acc=i.accounting()
        self.assertGreater(acc['dense_buckets'],0)
        self.assertLess(acc['total_bytes'],acc['legacy_flat_total_bytes'])
        self.assertLess(acc['support_bytes'],Hierarchical(edges,'sparse').accounting()['support_bytes'])
        self.assert_exact(edges,[q(A,C),q(A,C,m=middles[-1]),q(A,C,m=middles[0])])
    def test_immutable_issued_data(self):
        i=Hierarchical({e(R,A,B),e(S,B,C)},'sparse')
        with self.assertRaises(AttributeError):i.edge_count=0
        with self.assertRaises(TypeError):i.groups[('bad',)]={}
        g=next(iter(i.groups.values()))
        with self.assertRaises(TypeError):g[('bad',0)]=None
        s=next(iter(g.values()))
        with self.assertRaises(dataclasses.FrozenInstanceError):s.data=b''
        self.assertIs(type(s.data),bytes)
        with self.assertRaises(TypeError):i.lookup['w'][A]=99
    def test_packet_corruption_and_coherent_rehash(self):
        i=Hierarchical({e(R,A,B),e(S,B,C)},'hfilter',11,64);p=i.pack()
        self.assertRaises(ValueError,Hierarchical.unpack,p,'0'*64)
        bad=bytearray(p[:-32]);bad[-1]^=1
        corrupt=rehash_body(bytes(bad)) # recomputed outer checksum and external hash
        self.assertRaises(ValueError,Hierarchical.unpack,corrupt,digest(corrupt))
        mlen=struct.unpack('<I',p[4:8])[0];m=json.loads(p[8:8+mlen]);m['groups'][0][-1]=100000
        meta=json.dumps(m,sort_keys=True,separators=(',',':')).encode()
        corrupt=rehash_body(b'P92H'+struct.pack('<I',len(meta))+meta+p[8+mlen:-32])
        self.assertRaises(ValueError,Hierarchical.unpack,corrupt,digest(corrupt))
    def test_empty_and_duplicate(self):
        self.assert_exact(set(),[q(A,C)])
        i=Hierarchical([e(R,A,B)]*3,'sparse')
        self.assertEqual(i.edge_count,1)
        self.assertEqual(i.query(q(A,C)),())
    def test_random_distinct_graph_topologies(self):
        # Independent seed and exhaustive exact oracle, no native or archive claim.
        rng=random.Random(38491)
        entities=[Entity(cls,n) for cls in ('person','place') for n in ('a','b','c','x')]
        for _ in range(5):
            edges={e(rng.choice((R,S,D)),rng.choice(entities),rng.choice(entities),rng.choice(('w','other')),rng.choice((CON,('night',))),rng.choice((TR,('other',)))) for j in range(60)}
            queries=[q(rng.choice(entities),rng.choice(entities),rng.choice((R,S,D)),rng.choice((R,S,D)),rng.choice((None,*entities)),rng.choice(('w','other')),rng.choice((CON,('night',))),rng.choice((TR,('other',)))) for j in range(40)]
            self.assert_exact(edges,queries)
if __name__=='__main__':unittest.main(verbosity=2)
