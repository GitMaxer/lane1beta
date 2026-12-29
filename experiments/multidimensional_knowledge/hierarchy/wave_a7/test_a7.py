import unittest
import numpy as np
from experiment_a7 import *

class A7Test(unittest.TestCase):
    def test_variable_cardinality_and_dose(self):
        rows=make_world(281,"saturating","balanced","stationary")
        count=rows["old_train"][1].sum(0)+rows["new_train"][1].sum(0)
        rare=[i for i in range(S.leaves)if i%S.levels in RARE]
        unknown=[i for i in range(S.leaves)if i%S.levels>=KNOWN]
        self.assertTrue(np.all(count[rare]==4));self.assertTrue(np.all(count[unknown]==0))
        c=rows["old_train"][1][:,:S.leaves].reshape(-1,FACETS,S.levels).sum(-1)
        self.assertEqual(set(c.flatten()),{0,1,2})
        v={i for i in unknown if rows["unknown_val"][1][:,i].any()}
        t={i for i in unknown if rows["unknown_test"][1][:,i].any()}
        self.assertFalse(v&t);self.assertEqual(len(v),32);self.assertEqual(len(t),32)
        sets={k:set(map(tuple,r[2].reshape(len(r[2]),-1)))for k,r in rows.items()if k!="old_shift"}
        for i,k in enumerate(sets):
            for l in list(sets)[i+1:]:self.assertFalse(sets[k]&sets[l])
    def test_mixed_unknown_and_no_forced_one(self):
        n=8;score=np.zeros((n,S.labels));y=np.zeros((n,S.labels),dtype=bool)
        seen=np.ones(S.leaves,dtype=bool)
        for ids in groups()[:-1]:
            seen[ids[-1]]=False
            y[:3,ids[:2]]=True;score[:3,ids[:2]]=2.
            y[3:5,ids[-1]]=True
            y[5:7,[ids[0],ids[-1]]]=True;score[5:7,ids[0]]=2.
        t=group_threshold(score,y,seen);pred=score>=t;pred[:,:S.leaves]&=seen[None,:]
        self.assertEqual(int(pred[0,:S.leaves].sum()),16)
        u=unknown_eval(pred,y,seen)
        self.assertEqual(u["unknown_only_refusal"],1.)
        self.assertEqual(u["mixed_known_recall"],1.)
        self.assertEqual(u["mixed_false_predictions_per_facet"],0.)
    def test_false_provenance(self):
        c=provenance_control()
        self.assertFalse(c["genuine_false_edge_accepted"])
        self.assertTrue(c["both_coherent_corrupt_accepted"])
        self.assertTrue(c["renamed_copy_refused"])
    def test_generalized_bounded_contract(self):
        rows=make_world(281,"occluded","balanced","stationary")
        xt,yt,_=rows["old_train"];xa,ya,_=rows["new_train"]
        old=local_stats(xt,yt);new=local_stats(xa,ya);combined=combine(old,new)
        oldb,b=grow_sensor(old,new)
        aff=add_stats(build_stats((xt,yt)),build_stats((xa,ya)))
        m=fit_generalized(b,combined,aff,yt,ya,conditional=True)
        self.assertLessEqual(m.bytes,MEMORY_BUDGET)
        self.assertTrue(np.isfinite(m.predict(xt[:4])).all())
        self.assertTrue(np.array_equal(oldb.encode(xt[:4]),b.encode(xt[:4])[:,:KOLD]))
if __name__=="__main__":unittest.main()
