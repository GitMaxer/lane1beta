import unittest
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.lattice import Field
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration,held,write,draw
from .content import search

def cue(state,drop=0):
    return Field(tuple(sorted((i,level,p) for i,(level,p) in state.items())[drop:]))
def compare(a,b):
    if (a.status,a.candidate,a.eligible,a.tied)!=(b.status,b.candidate,b.eligible,b.tied):
        raise AssertionError((a,b))
    # Compare ranking for separated distances and set parity of close ties.
    aa={h.address:h.distance for h in a.hits};bb={h.address:h.distance for h in b.hits}
    if set(aa)!=set(bb):raise AssertionError((aa,bb))
    np.testing.assert_allclose([aa[k] for k in bb],list(bb.values()),atol=1e-10,rtol=0)

class ContentTests(unittest.TestCase):
    def test_exact_metric_facets_levels_and_fallback(self):
        for seed in (9851,9857):
            c=fit(calibration(seed),HOME,"sense");b,states,_=held(seed,64,.25)
            m=ManifoldMemory.acquire(b,("sense",),(c,))
            for who in ("held-0","held-19","held-63"):
                for drop in (0,3,7):
                    q=cue(states[who],drop)
                    for w in (0.,.5,1.):
                        # Top-k ties can have different bit-level ordering at
                        # identical ordinal distances; compare complete rank
                        # for small cue coverage and robust decision parity.
                        a=search(m,HOME,"sense","agent","patient",q,prune=False,top_k=16,level_weight=w)
                        r=search(m,HOME,"sense","agent","patient",q,reference=True,prune=False,top_k=16,level_weight=w)
                        self.assertEqual((a.status,a.candidate,a.tied,a.eligible),(r.status,r.candidate,r.tied,r.eligible))
                        common=set(h.address for h in a.hits)&set(h.address for h in r.hits)
                        d={h.address:h.distance for h in r.hits}
                        for h in a.hits:
                            if h.address in common:self.assertAlmostEqual(h.distance,d[h.address],places=10)
                        self.assertFalse(a.execution_permitted)
    def test_same_cue_new_memory_and_tie(self):
        c=fit(calibration(9851),HOME,"sense");b,s,_=held(9851,32);q=cue(s["held-0"])
        m=ManifoldMemory.acquire(b,("sense",),(c,))
        initial=search(m,HOME,"sense","agent","patient",q,min_margin=1e-6)
        self.assertEqual(initial.status,"candidate_only");self.assertEqual(initial.candidate[5],"held-0")
        write(b,"held-1",s["held-0"],1);m=m.refresh()
        tied=search(m,HOME,"sense","agent","patient",q,min_margin=1e-6)
        self.assertEqual(tied.status,"ambiguous");self.assertIsNone(tied.candidate)
        write(b,"held-0",draw(np.random.default_rng(42),False),1);m=m.refresh()
        change=search(m,HOME,"sense","agent","patient",q,min_margin=1e-6)
        self.assertEqual(change.status,"candidate_only");self.assertEqual(change.candidate[5],"held-1")
    def test_safe_bound_and_budget(self):
        c=fit(calibration(9851),HOME,"sense");b,s,_=held(9851,64)
        # One page with full support; later pages have only half the query
        # facets. No relation/candidate authority from this indexing step.
        for who in sorted(s)[8:]:
            write(b,who,dict(list(s[who].items())[:4]),1)
        m=ManifoldMemory.acquire(b,("sense",),(c,))
        q=cue(s[sorted(s)[0]])
        p=search(m,HOME,"sense","agent","patient",q,top_k=1,min_margin=1e-6)
        full=search(m,HOME,"sense","agent","patient",q,top_k=1,min_margin=1e-6,prune=False,reference=True)
        compare(p,full)
        self.assertLessEqual(p.decoded_pages,full.decoded_pages)
        self.assertEqual(search(m,HOME,"sense","agent","patient",q,max_pages=1,prune=False).status,"budget")
if __name__=="__main__":unittest.main()
