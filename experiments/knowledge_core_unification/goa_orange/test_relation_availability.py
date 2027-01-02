import unittest
import numpy as np
from .factorized_relation_atlas import HybridMaskedAtlas,ExemplarAtlas,DenseAtlas,exact_candidate_equal
from .relation_availability import migrate_numeric,MutableDenseRelationAtlas,dense_from_hybrid,choose_migration_storage
from .test_factorized_relation_atlas import rec

class AvailabilityTests(unittest.TestCase):
    def test_exact_migrating_actors_and_classes(self):
        rng=np.random.default_rng(42);r=[rec(u,c,tuple(rng.normal(size=8)))for u in range(12)for c in 'ABCD'if not(u==0 and c=='B')and not(u==1 and c=='C')];m=HybridMaskedAtlas(r,min_groups=3);old=[v for v in r if v.actor in (0,1,2)]
        # 0 gains B; 1 loses A; 2 entirely retires; 19 new actor/context.
        new=[v for v in old if v.actor!=2 and not(v.actor==1 and v.context=='A')]+[rec(0,'B',tuple(rng.normal(size=8))),rec(19,'E',tuple(rng.normal(size=8))),rec(19,'D',tuple(rng.normal(size=8)))]
        expected=[v for v in r if v.actor not in (0,1,2)]+new;oracle=DenseAtlas(expected,min_groups=3)
        for model in (m,dense_from_hybrid(m),ExemplarAtlas(r,3)):
            out,stats=migrate_numeric(model,old,new);self.assertEqual(out.evidence,oracle.evidence);self.assertEqual(stats.actors_added,1);self.assertEqual(stats.actors_removed,1);self.assertEqual(stats.contexts_added,1)
            for a in out.contexts:
                for b in out.contexts:
                    if a!=b:self.assertTrue(exact_candidate_equal(out.query(a,b),oracle.query(a,b)))
            self.assertEqual(model.evidence,m.evidence) # input object not mutated
    def test_below_threshold_intersection_retained(self):
        r=[rec(0,'A',(1.,)),rec(0,'B',(3.,)),rec(1,'A',(2.,)),rec(2,'B',(8.,))];m=MutableDenseRelationAtlas(r,min_groups=2);self.assertEqual(m.query('A','B').status,'insufficient_shared_actors')
        old=[r[2]];new=old+[rec(1,'B',(6.,))];z,_=migrate_numeric(m,old,new);self.assertEqual(z.query('A','B').displacement,(3.,));self.assertEqual(z.query('A','B').actors,(0,1))
    def test_missing_old_refusal_rollback_and_unrelated_pair(self):
        r=[rec(u,c,(float(u+i),.1*i))for u in range(6)for i,c in enumerate('ABCDE')];m=HybridMaskedAtlas(r);before=m.query('C','D');old=[v for v in r if v.actor==0];new=[v for v in old if v.context!='A']
        with self.assertRaises(ValueError):migrate_numeric(m,old[:-1],new)
        self.assertEqual(m.query('C','D'),before);z,_=migrate_numeric(m,old,new);self.assertTrue(exact_candidate_equal(z.query('C','D'),before))
    def test_adaptive_no_aggregate_inversion(self):
        r=[rec(u,c,(float(u+i),.1*i))for u in range(6)for i,c in enumerate('ABCDE')];h=HybridMaskedAtlas(r);d=dense_from_hybrid(h);choice=choose_migration_storage(d)
        self.assertEqual(choice.kind,'dense');self.assertIn('hybrid',choice.unavailable);self.assertIn('exemplar',choice.unavailable)
        choice=choose_migration_storage(d,known_records=r);self.assertNotIn('hybrid',choice.unavailable)
        for a in h.contexts:
            for b in h.contexts:
                if a!=b:self.assertTrue(exact_candidate_equal(choice.model.query(a,b),h.query(a,b)))
    def test_exact_mutable_dense_exemplar_wire_and_threshold_migration(self):
        from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas
        r=[rec(0,'A',(1.,)),rec(0,'B',(3.,)),rec(1,'A',(2.,)),rec(2,'B',(8.,))]
        for m in (MutableDenseRelationAtlas(r,min_groups=2),ExemplarAtlas(r,min_groups=2)):
            cap=pack_numeric_atlas(m);z=restore_numeric_atlas(cap.wire,cap.sha);self.assertEqual(cap.payload_bytes,m.model_bytes);self.assertEqual(pack_numeric_atlas(z),cap)
            q,_=migrate_numeric(z,(r[2],),(r[2],rec(1,'B',(6.,))));self.assertEqual(q.query('A','B').displacement,(3.,));self.assertEqual(q.query('A','B').actors,(0,1))
    def test_many_random_migrations_exact_across_all_storage_modes(self):
        from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas
        rng=np.random.default_rng(907);records={(u,c):rec(u,c,tuple(rng.normal(size=4)))for u in range(12)for c in 'ABCDE'if rng.random()>.3};models=[HybridMaskedAtlas(records.values(),2),MutableDenseRelationAtlas(records.values(),2),ExemplarAtlas(records.values(),2)]
        for step in range(24):
            u=int(rng.integers(16));c=chr(ord('A')+int(rng.integers(7)));old=tuple(v for k,v in records.items()if k[0]==u);updated=dict(records)
            if (u,c)in updated:
                if step%3:del updated[u,c]
                else:updated[u,c]=rec(u,c,tuple(rng.normal(size=4)*1e-20))
            else:updated[u,c]=rec(u,c,tuple(rng.normal(size=4)))
            new=tuple(v for k,v in updated.items()if k[0]==u);oracle=DenseAtlas(updated.values(),2)
            for i,m in enumerate(models):
                z,_=migrate_numeric(m,old,new,known_records=tuple(updated.values()));cap=pack_numeric_atlas(z);z=restore_numeric_atlas(cap.wire,cap.sha)
                for a in oracle.contexts:
                    for b in oracle.contexts:
                        if a!=b:self.assertTrue(exact_candidate_equal(z.query(a,b),oracle.query(a,b)))
                models[i]=z
            records=updated
