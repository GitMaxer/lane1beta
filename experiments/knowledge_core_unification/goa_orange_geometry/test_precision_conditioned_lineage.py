import unittest
import numpy as np
from .precision_conditioned_lineage import (WIDTH,BUDGETS,RADIAL,radial_cap,PrecisionConditionedChart,direction_bank,perturb,pair_inventory,fit_precision_chart,score_pair_draws)
from .benchmark_taxonomy_lineage_geometry import sampled_inventory
from .benchmark_precision_conditioned_lineage import guard
from .taxonomy_prefix_batch import encode_prefix_batch
from .lineage_precision_certificate import relative_noise_radius,difference_norm_upper


def lineage(i):return ('d__a',f'p__p{i//24}',f'c__c{i//24}',f'o__o{i//12}',f'f__f{i//4}',f'g__g{i//2}',f's__s{i}')


class PrecisionConditionedTests(unittest.TestCase):
    def test_Derived_cap_and_no_budget_extrapolation(self):
        c=[radial_cap(s) for s in BUDGETS];self.assertTrue(c[0]>c[1]>c[2]);self.assertTrue(all(any(v<=x for v in RADIAL) for x in c))
        with self.assertRaises(ValueError):radial_cap(.2)
        sigma=.01;meta=np.ones(16);meta[10]=sigma;meta[11]=radial_cap(sigma);m=PrecisionConditionedChart('hyperbolic_nested_rotor',.5,64,3,meta,'a'*64,sigma);m.validate_declared_budget(.001)
        with self.assertRaises(ValueError):m.validate_declared_budget(.05)
        meta[10]=.001
        with self.assertRaises(ValueError):PrecisionConditionedChart('hyperbolic_nested_rotor',.5,64,3,meta,'a'*64,sigma)

    def test_deterministic_FIT_noise_and_source_chart(self):
        inv=sampled_inventory(tuple(lineage(i) for i in range(120)),'b'*64,5,11,pair_cap=3,ancestor_cap=12,query_cap=4);bank=pair_inventory(inv);dirs=[direction_bank(bank.prefixes,7,f'fit:{i}') for i in range(2)];cal=[direction_bank(bank.prefixes,7,f'cal:{i}') for i in range(2)]
        np.testing.assert_array_equal(dirs[0],direction_bank(bank.prefixes,7,'fit:0'));self.assertFalse(np.array_equal(dirs[0],cal[0]));np.testing.assert_allclose(np.linalg.norm(dirs[0],axis=1),1.,atol=2e-15,rtol=0)
        for mode,variant in (('hyperbolic_nested_rotor',.5),('euclidean_rank_slots',.1),('euclidean_prefix_sum',1.),('euclidean_nested_rotor',.75)):
            a=fit_precision_chart(bank,dirs,mode,variant,7,.01);b=fit_precision_chart(bank,dirs,mode,variant,7,.01);self.assertEqual(a.state_digest,b.state_digest);self.assertEqual(a.code_numeric_bytes,512);self.assertEqual(a.metadata_numeric_bytes,128);self.assertEqual(score_pair_draws(a,bank,cal),score_pair_draws(b,bank,cal))
            x=a.encode_many(bank.prefixes);np.testing.assert_array_equal(encode_prefix_batch(a,bank.prefixes).codes,x);q=perturb(x,dirs[0],.01)
            for i in range(len(x)):self.assertLessEqual(difference_norm_upper(x[i],q[i]),relative_noise_radius(q[i],.01))
            with self.assertRaises(ValueError):a.metadata.flags.writeable=True
        with self.assertRaises(ValueError):fit_precision_chart(bank,dirs[:1],'hyperbolic_nested_rotor',.5,7,.01)

    def test_Coverage_guard_does_not_promote_RMSE_alone(self):
        def row(r,cert,correct,raw):return dict(pairs=dict(mean_noisy_rmse=r),certificate=dict(counts=dict(lists=300,certified=cert,certified_correct=correct,raw_correct=raw,false_certificates=0)))
        e=row(1,280,275,290);h=row(.5,270,270,285);self.assertFalse(guard(h,e)['qualified']);h=row(.5,275,272,285);self.assertTrue(guard(h,e)['qualified']);h=row(.99,300,300,300);self.assertFalse(guard(h,e)['qualified'])

if __name__=='__main__':unittest.main()
