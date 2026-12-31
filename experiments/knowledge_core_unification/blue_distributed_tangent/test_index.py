from dataclasses import replace
import unittest
from ..hkb.bound_world import HOME
from .manifold_world import calibration,held,write,draw
from .manifold import fit,ManifoldMemory
from .index_plan import IndexPlan
from .content import search
from .test_content import cue,compare
import numpy as np

class IndexTests(unittest.TestCase):
    def test_bounded_layout_plan_parity_and_revision(self):
        chart=fit(calibration(9991),HOME,"sense");b,s,_=held(9991,128,.25)
        m=ManifoldMemory.acquire(b,("sense",),(chart,),seed=9991)
        plan=IndexPlan.compile(m,max_bytes=1<<18);small=IndexPlan.compile(m,max_bytes=400)
        q=cue(s["held-0"]);args=(m,HOME,"sense","agent","patient",q)
        ref=search(*args,prune=False)
        compare(ref,search(*args,prune=False,index_plan=plan))
        compare(ref,search(*args,prune=False,index_plan=small))
        self.assertLess(len(small.entries),len(plan.entries))
        self.assertEqual(search(*args,index_plan=replace(plan)).status,"stale_index_plan")
        # Full fallback after altered mask or rank, unchanged layouts reuse.
        write(b,"held-0",draw(np.random.default_rng(42),False),1)
        m=m.refresh();new=(m,*args[1:])
        compare(search(*new,prune=False),search(*new,prune=False,index_plan=plan))
if __name__=="__main__":unittest.main()
