import unittest
from .plan_cost_selector import (ARMS,Workload,retained_upper,fit_models,memory_estimate,simple_choice,should_profile,recommend,gated_advice)
from .evaluate_plan_cost import evaluate_workloads,summarize,cal_gate,actual_cost
from .benchmark_plan_cost import load_policy

def fixture(n,D,label):
    profile=dict(fractions={'16':{'coord':.4,'pca':.8},'32':{'coord':.6,'pca':.9}},peak_bytes=100000,cpu_ms=2.,source_bytes=4096,authority_calls=1)
    regimes={'all/0.2':dict(selected_fraction=1.,runs=1.,threshold=.2,queries=8),'alternating_half/0.6':dict(selected_fraction=.5,runs=4.,threshold=.6,queries=8)}
    arms={}
    for i,m in enumerate(ARMS):
        retained=retained_upper(m,n,D);a=dict(retained_bytes=retained,setup_peak_bytes=retained+65536,setup_cpu_ms=1.+i*n/128.,setup_source_bytes=0 if m=='direct'else n*D*4,setup_authority_calls=1,regimes={})
        for k,r in regimes.items():
            a['regimes'][k]=dict(exact=8,query_peak_bytes=32768,mean_query_cpu_ms=(2+n/128)/(1+i*.1)*r['selected_fraction']+.1*r['runs'],source_payload=4000,source_hash=512,qualifier_hash=512,local=2000,promotion=0,query_gather=100,query_projection=100,pair_gather=0,basis_reads=100,query_indices=100,query_interactions=24,score_authority=0,qualifier_authority=8)
        arms[m]=a
    return dict(label=label,phase='dev',pages=n,width=D,profile=profile,regimes=regimes,arms=arms)

class CostSelectorTests(unittest.TestCase):
 def test_protocol_fit_and_advisory_bounds(self):
    load_policy()
    ps=[fixture(128,256,'a'),fixture(512,256,'b'),fixture(1024,512,'c')]
    model=fit_models(ps);w=Workload(512,256,.5,4,.2,16,2_000_000)
    for m in ARMS:self.assertGreaterEqual(memory_estimate(model,m,w),retained_upper(m,512,256))
    z=recommend(model,w,ps[1]['profile']);self.assertIn(z['choice'],ARMS);self.assertEqual(z['simple'],simple_choice(tuple(m for m in ARMS if memory_estimate(model,m,w)<=w.memory_cap),w))
    self.assertFalse(should_profile(model,Workload(512,256,.5,4,.2,1,2_000_000)))
    self.assertFalse(should_profile(model,Workload(512,256,.5,4,.96,100,2_000_000)))
    self.assertFalse(recommend(model,Workload(10000,256,1,1,.2,100,100_000_000),ps[1]['profile'])['switched'])
 def test_profile_charge_memory_and_gate(self):
    p=fixture(128,256,'cal');w=Workload(128,256,1,1,.2,16,1_000_000)
    a=actual_cost(p,'all/0.2','energy16',w,selection_ms=.1);b=actual_cost(p,'all/0.2','energy16',w,selection_ms=.1,profile=True)
    self.assertAlmostEqual(b['cpu_ms']-a['cpu_ms'],p['profile']['cpu_ms']);self.assertEqual(b['traffic']['profile_source'],4096)
    self.assertFalse(actual_cost(p,'all/0.2','full',Workload(128,256,1,1,.2,16,100))['feasible'])
    model=fit_models([p,fixture(512,256,'dev2')]);rows=evaluate_workloads([p],model);self.assertEqual(len(rows),40)
    s=summarize(rows);self.assertEqual(s['workloads'],40);self.assertIn('choices_wrong',s['policies']['model_profile'])
    g=cal_gate(s);self.assertIn('enabled',g)
    fake={'common_covered':10,'policies':{m:{'total_cpu_common_ms':100.,'cap_misses':0,'coverage':1.,'mean_regret_common':.1}for m in ('model_profile','simple','fixed_direct','fixed_full','fixed_hybrid','fixed_energy')}}
    self.assertFalse(cal_gate(fake)['enabled'])
    a=gated_advice(model,w,cal_gate(fake),profile=p['profile']);self.assertTrue(a['advice_only']);self.assertIsNone(a['recommended_plan']);self.assertFalse(a['profile_requested'])
