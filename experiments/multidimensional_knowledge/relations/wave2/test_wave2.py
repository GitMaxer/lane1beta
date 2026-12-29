import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_experiment import make
from sensory_chart import learn_chart,Chart
from local_rank_chart import learn_local_rank_chart
from generalized_relations import Step,fit_partial,ChartRelation,ExactGraph,CuePlanner,infer,hypotheses,consensus
from relation_learning import SparseIdentitySpace,Grounding
from run_wave2 import run,sensory,TRAIN,observed_steps,SHIFT,SWAP,GATE,COLLAPSE,CONFLICT,SPARSE,NONLINEAR

class ChartRelations(unittest.TestCase):
 def setUp(self):
  self.oracle,self.ground,self.mentions,_,self.commands,_,_=make(127)
  self.ids=tuple(self.oracle.by_id);self.steps=observed_steps(self.oracle)
  self.raw=sensory(self.oracle,127,.12,'product');self.chart,self.means=learn_local_rank_chart(self.raw)
  self.model=ChartRelation(self.chart,self.steps,self.ids);self.planner=CuePlanner(self.ids,self.ground,self.steps,self.commands)
 def command(self,x,*cues):
  uid=self.oracle.by_coord[x];return ('please',*self.mentions[uid],*tuple(t for c in cues for t in c),'now')
 def test_no_supplied_coordinate_local_rank_chart(self):
  self.assertEqual(self.chart.status,'learned_chart');q=dict(self.chart.coordinates)
  for a in self.ids:
   for b in self.ids:
    self.assertEqual(sum(x==y for x,y in zip(q[a],q[b])),sum(x==y for x,y in zip(self.oracle.by_id[a],self.oracle.by_id[b])))
 def test_non_square_factor_sizes_inferred(self):
  v={}
  for a in range(3):
   for b in range(4):
    z=np.zeros(7);z[a]=z[3+b]=1;v[f'{a}-{b}']=np.stack((z,z,z,z))
  chart,_=learn_local_rank_chart(v);self.assertEqual(chart.status,'learned_chart');self.assertEqual(sorted(chart.sizes),[3,4])
 def test_invalid_or_duplicate_observation_abstains(self):
  data=dict(self.raw);data[self.ids[0]]=data[self.ids[1]];chart,_=learn_local_rank_chart(data);self.assertNotEqual(chart.status,'learned_chart')
  bad=dict(self.raw);bad[self.ids[0]]=[(float('nan'),)]*8
  with self.assertRaises(ValueError):learn_local_rank_chart(bad)
 def test_random_nonproduct_not_inferred(self):
  chart,_=learn_local_rank_chart(sensory(self.oracle,127,.02,'random'));self.assertNotEqual(chart.status,'learned_chart')
 def test_split_repeat_agreement_gate(self):
  data={};a,b=self.ids[:2]
  # Alternate two different exact identity-to-chart assignments. Full mean
  # may fit some structure, but independent halves may not agree.
  for uid,v in self.raw.items():
   alt=self.raw[b]if uid==a else self.raw[a]if uid==b else v
   data[uid]=tuple(v[i]if i%2==0 else alt[i]for i in range(len(v)))
  chart,_=learn_local_rank_chart(data);self.assertNotEqual(chart.status,'learned_chart')
 def test_nonbijective_and_partial_guard(self):
  x=(0,3);r=infer(self.model,self.planner,self.command(x,COLLAPSE));self.assertEqual(r.identity,self.oracle.by_coord[(0,3)])
  r=infer(self.model,self.planner,self.command((0,3),GATE));self.assertEqual(r.identity,self.oracle.by_coord[(1,3)])
  r=infer(self.model,self.planner,self.command((1,0),GATE));self.assertIsNone(r.identity);self.assertEqual(r.status,'observed_closed_domain')
 def test_contradiction_and_uncertainty_chain(self):
  r=infer(self.model,self.planner,self.command((2,0),SHIFT,CONFLICT,SWAP));self.assertIsNone(r.identity);self.assertEqual(r.status,'contradictory_observations');self.assertEqual(r.failed_step,1);self.assertEqual(r.path,(self.oracle.by_coord[(2,0)],self.oracle.by_coord[(3,0)]))
 def test_partial_chain_closed_without_inventing_endpoint(self):
  r=infer(self.model,self.planner,self.command((0,1),SHIFT,GATE,SWAP));self.assertIsNone(r.identity);self.assertEqual(r.failed_step,1);self.assertEqual(r.status,'observed_closed_domain');self.assertEqual(r.path[-1],self.oracle.by_coord[(1,1)])
 def test_underconstrained_and_nonseparable_refusal(self):
  r=infer(self.model,self.planner,self.command((0,1),SPARSE));self.assertIsNone(r.identity)
  r=infer(self.model,self.planner,self.command((0,2),NONLINEAR));self.assertIsNone(r.identity);self.assertEqual(r.status,'unsupported_output_hypothesis')
 def test_missing_support_cannot_be_filled(self):
  hs=hypotheses([(0,0),(1,1)],[0,1],(3,3));self.assertEqual(consensus(hs,(0,0)),0);self.assertIsNone(consensus(hs,(0,1)));self.assertIsNone(consensus(hs,(2,2)))
 def test_contradictory_graph_also_refuses(self):
  g=ExactGraph(self.ids,self.steps);r=infer(g,self.planner,self.command((0,0),CONFLICT));self.assertIsNone(r.identity);self.assertEqual(r.status,'contradictory_observations')
 def test_same_actual_data_dense_negative_advantage(self):
  r=run(127,.12,'product',learn_local_rank_chart);a=r['comparison']['learned_chart'];d=r['comparison']['dense_ridge_sensor'];self.assertEqual(a['unseen_bijective']['correct_defined'],21);self.assertEqual(d['unseen_bijective']['correct_defined'],21);self.assertEqual(a['out_of_class_nonlinear']['defined_abstain'],7);self.assertEqual(d['out_of_class_nonlinear']['wrong_defined_answer'],7)
if __name__=='__main__':unittest.main()
