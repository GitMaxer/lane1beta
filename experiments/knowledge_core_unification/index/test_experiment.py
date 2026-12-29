#!/usr/bin/env python3
"""Independent small contract tests for the detached unified index."""
import unittest
import numpy as np
from experiment import (Source, Sensor, Chart, Posting, Relation, Ledger, state, labels,
                        opaque, dense_members, exact_score, rank, path_brute,
                        INVALID,CONFLICT,UNKNOWN,ABSENT,CARDS,F,PARENT,PART,ROLE,sha)
class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rg=np.random.default_rng(3491);cls.sensor=Sensor(rg);cls.chart=Chart(cls.sensor,rg)
    def fixture(self):
        r=np.random.default_rng(3493)
        s=Source(256,r,self.sensor,self.chart);p=Posting(s);g=Relation(s,r);l=Ledger(s,p,g)
        return r,s,p,g,l
    def test_explicit_states(self):
        h=np.array([77],np.uint64)
        values=np.array([[[0,0],[0,1],[ABSENT,ABSENT],[0,UNKNOWN],[2,2],[3,3]]],np.int16)
        auth=np.full((1,F,2),77,np.uint64);groups=np.arange(F*2,dtype=np.uint64).reshape(1,F,2)
        auth[0,4,1]=78;groups[0,5,1]=groups[0,5,0]
        self.assertEqual(state(values,auth,groups,h).tolist(),[[0,CONFLICT,ABSENT,UNKNOWN,INVALID,INVALID]])
    def test_opaque_identity_alias_and_rank(self):
        r,s,p,g,l=self.fixture()
        self.assertNotEqual(int(s.handles[0]),int(s.handles[1]))
        self.assertTrue(np.array_equal(s.geometry[0],s.geometry[1]))
        self.assertEqual(s.slot(int(s.handles[0])),0)
        with self.assertRaises(KeyError):s.slot(int(s.handles[s.allocator]))
        a,_,_=g.path(np.array([0],np.int32),((PARENT,0),),'csr')
        b,_,_=g.path(np.array([1],np.int32),((PARENT,0),),'csr')
        self.assertFalse(np.array_equal(a,b))
        ids=np.array([0,1],np.int32);v=s.geometry[0].astype(np.float64);sc=exact_score(s.geometry,v,ids)
        self.assertEqual(float(sc[0]),float(sc[1]))
        ranked,_=rank(s,ids,sc)
        self.assertLess(int(s.handles[ranked[0]]),int(s.handles[ranked[1]]))
    def test_source_atomic_and_status_update(self):
        r,s,p,g,l=self.fixture()
        bad=l.event(100,(0,1),r,fault='misbound');before=l.digest()
        self.assertEqual(l.apply(bad),'receipt');self.assertEqual(l.digest(),before)
        e=l.event(100,(0,1),r,fault='explicit_conflict');before=l.digest()
        self.assertEqual(l.apply(e,inject=True),'rollback');self.assertEqual(l.digest(),before)
        self.assertEqual(l.apply(e),'committed');self.assertEqual(s.observed[100,0],CONFLICT)
        after=l.digest();self.assertEqual(l.apply(e),'duplicate');self.assertEqual(l.digest(),after)
        changed=dict(e);changed['values']=e['values'].copy();changed['values'][0,0]=2
        self.assertEqual(l.apply(changed),'conflict');self.assertEqual(l.digest(),after)
        stale=dict(e);stale['event']+=1000
        self.assertEqual(l.apply(stale),'stale');self.assertEqual(l.digest(),after)
        p.verify()
        a,_=p.query(((0,CONFLICT),));self.assertIn(100,a)
    def test_relation_current_version_and_group_guard(self):
        r,s,p,g,l=self.fixture()
        edge=g.event(100,101,ROLE);res=g.append(edge)
        self.assertEqual(res[0],'committed');i=res[1]
        self.assertEqual(g.append(edge),('duplicate',i))
        conflict=dict(edge);conflict['kind']=PART
        self.assertIsNone(g.append(conflict))
        bad=g.event(100,101,ROLE,'correlated');self.assertIsNone(g.append(bad))
        e=l.event(100,(2,),r);self.assertEqual(l.apply(e),'committed')
        self.assertFalse(bool(g.eligible(np.array([i],np.int32))[0]))
        self.assertIsNone(g.append(edge)) # old endpoint revision not current
        new=g.event(100,101,ROLE);self.assertEqual(g.append(new)[0],'committed')
        for d in (0,1):
            starts=np.array([100 if d==0 else 101],np.int32)
            x,w,_=g.path(starts,((ROLE,d),),'csr')
            y,z=path_brute(g,starts,((ROLE,d),))
            self.assertTrue(np.array_equal(x,y));self.assertTrue(np.array_equal(w,z))
    def test_retract_append_no_recode_and_compact(self):
        r,s,p,g,l=self.fixture()
        old_id=int(s.handles[200]);old_geom=s.geometry[200].copy()
        e=l.event(200,tuple(range(F)),r,'retract');self.assertEqual(l.apply(e),'committed')
        with self.assertRaises(KeyError):s.slot(old_id)
        self.assertTrue(np.array_equal(old_geom,s.geometry[200]))
        slot=s.allocator;e=l.event(slot,tuple(range(F)),r,'append');self.assertEqual(l.apply(e),'committed')
        self.assertNotEqual(int(s.handles[slot]),old_id);self.assertEqual(s.slot(int(s.handles[slot])),slot)
        p.verify();ids=s.handles.copy();geom=s.geometry.copy();edgeids=g.edge_ids.copy()
        p.compact();g.rebuild();p.verify()
        for a,b in [(ids,s.handles),(geom,s.geometry),(edgeids,g.edge_ids)]:self.assertTrue(np.array_equal(a,b))
    def test_exact_filtered_scores(self):
        r,s,p,g,l=self.fixture()
        query=((0,1),(1,4));ids,_=p.query(query);self.assertTrue(np.array_equal(ids,dense_members(s,query)))
        v=s.geometry[12].astype(np.float64)
        full=exact_score(s.geometry,v);sub=exact_score(s.geometry,v,ids)
        self.assertTrue(np.array_equal(full[ids],sub))
        a,x=rank(s,ids,full[ids]);b,y=rank(s,ids,sub)
        self.assertTrue(np.array_equal(a,b));self.assertTrue(np.array_equal(x,y))
if __name__=='__main__':unittest.main()
