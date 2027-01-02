import unittest,itertools,tempfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from global_event_search import choose,global_deck
from causal_swap_search import K,local_choices,events
from role_view import view_direction
from branchwise_readout import branchwise
from device_resident_search import resident
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from observe_pre import observe_pre
from phase_scan import _actual_tick,_checkpoint
class BTests(unittest.TestCase):
 def test_dynamic_count_program_optimal(self):
    rng=np.random.default_rng(42)
    for _ in range(20):
       xs=[]
       for z in range(3):
        opts=[(0.,0,0,0.,0,0)];opts.extend((.35,int(rng.integers(-2,3)),int(rng.integers(-2,3)),float(rng.random()),i,i) for i in range(1,5));xs.append(SimpleNamespace(options=tuple(opts)))
       r=choose(xs);path=r['path'];selected=[x.options[i] for x,i in zip(xs,path)];self.assertEqual(sum(v[1] for v in selected),0);self.assertEqual(sum(v[2] for v in selected),0)
       brute=max(sum(opt[3] for opt in v) for v in itertools.product(*(x.options for x in xs)) if sum(opt[1] for opt in v)==0 and sum(opt[2] for opt in v)==0);self.assertAlmostEqual(r['score'],brute,places=12)
 def test_global_deck_size(self):
    rng=np.random.default_rng(43);g=rng.normal(6.7,.1,64);d=rng.normal(size=64);m=rng.normal(size=64);o=np.ones(64,bool);x=global_deck(g,d,m,np.ones(64),o,m>0,42);self.assertEqual(x.shape,(K,64));np.testing.assert_allclose(x.mean(1),0,atol=1e-12)
 def test_role_view_invariant_to_omitted_coordinates(self):
    rng=np.random.default_rng(44);a=rng.normal(size=(32,7));b=rng.normal(size=7);ff=rng.normal(size=(32,64));c=rng.normal(size=(7,64));d=view_direction(a,b,ff,c,.5,'role');b[[2,4,5,6]]+=rng.normal(size=4)*10;c[[2,4,5,6]]+=rng.normal(size=(4,64))*10;np.testing.assert_array_equal(d,view_direction(a,b,ff,c,.5,'role'))
 def test_branchwise_gate_shape(self):
    rng=np.random.default_rng(45);mask=np.arange(7)[:,None]==np.arange(64)[None,:]%7;w=rng.normal(size=(7,64));c=rng.normal(size=(7,64))*mask;alpha=rng.random((32,7));ff=rng.normal(size=(32,64));v=branchwise(alpha,ff,c,w,mask,np.ones((1,32,7)));np.testing.assert_allclose(v,branchwise(alpha,ff,c,w,mask),rtol=0,atol=1e-12)
 def test_actual_resident_exact(self):
    torch.set_num_threads(1);rng=np.random.default_rng(46)
    with tempfile.TemporaryDirectory() as t:
      q=scaled_owner(19057,Path(t),columns=2,neurons=32,stochastic=False);src=ExpandedSource(q,19057);old=_checkpoint(q)
      try:
       with q.evaluation_context(strict_content=True):
        for i in range(4):
         with observe_pre(q) as (diag,pre):_actual_tick(q,src,FIT[i],'stock')
         for key,p in pre.items():
          z=diag[key];g=torch.tensor(z['g_tree']);d=rng.normal(size=g.shape[1]);a=local_choices(p,g,d,123,'random');b=resident(p,g,d,123,'random');
          for j in range(6):np.testing.assert_array_equal(a[j],b[j]);self.assertEqual(a[6][0]['index'],b[6][0]['index'])
       self.assertEqual(_checkpoint(q),old)
      finally:q.close()
if __name__=='__main__':unittest.main()
