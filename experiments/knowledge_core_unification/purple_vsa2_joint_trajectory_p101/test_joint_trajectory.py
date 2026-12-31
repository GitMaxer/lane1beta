"""Independent held branches on actual Wave14 A/B APIs; CPU, synthetic, no native ticks."""
import unittest
from dataclasses import replace
import numpy as np

from ..hkb.alternatives import VERSION
from ..hkb.bound_world import HOME, PATHS, FACETS, calibration, world, report, target
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS, decode, encode
from ..hkb.superposition import Memory, Page
from ..hkb.trajectory import freeze
from ..hmce.vsa2_projector.atlas_benchmark import World
from ..hmce.vsa2_projector.semantic_atlas import Catalog
from ..global_merge.unified_read import read as baseline
from .joint_trajectory import read, current

P, Q, MIX = (1.,0.,0.), (0.,1.,0.), (.5,.5,0.)
AXES = FACETS[:2]


def setup(seed, width):
    s = World(seed)
    s.ctx = HOME[1]
    a = Catalog("purple-joint")
    a.birth(s.ctx, s.obs(s.x(0,128)), s.obs(s.x(0,48)), s.obs(s.x(4,48)))
    w = world(seed,4)
    state = {k: MIX for k in AXES}
    for g in ("red","blue"):
        w.body.write(report("obs-held-0",g,"held-0",state,1), expected_prior=0)
    cal,maps,_ = calibration(seed)
    p = freeze(cal,HOME,("a","b"))
    m = Memory.acquire(w.body,("sense",),width=width,seed=seed)
    return w, a, s.x(0,1)[0], m, p, maps


def alt(query, pairs, *, masses=None, uncertain=False):
    data = decode(query)
    data["version"] = VERSION
    data.pop("micro")
    data.pop("levels")
    data["uncertain"] = uncertain
    for i in AXES:
        data["cue64"][i] = 1.
    data["alternatives"] = [
        {"id":f"parse-{j}","mass":(1/len(pairs) if masses is None else masses[j]),
         "dependence":"unknown","levels":{LABELS[k]:(k*7+1)%64 for k in AXES},
         "micro":{LABELS[k]:list(v) for k,v in zip(AXES, pair, strict=True)}}
        for j,pair in enumerate(pairs)
    ]
    return encode(data)


def assert_components(test, actual, expect):
    table = dict(actual)
    test.assertEqual(set(table), {LABELS[k] for k in expect})
    for i,row in expect.items():
        np.testing.assert_allclose(table[LABELS[i]],row,atol=1e-10,rtol=0.)


class TestJointTrajectory(unittest.TestCase):
    def test_equal_marginal_full_branches_and_exact_operator(self):
        for seed in (9621,9631,9643):
            for width in (256,512):
                w,a,v,m,p,maps = setup(seed,width)
                q = w.queries["held-0"]
                for path in PATHS:
                    # Equal input marginals; different correlation.
                    results = []
                    for pairs in ([(P,P),(Q,Q)],[(P,Q),(Q,P)]):
                        raw = alt(q,pairs)
                        self.assertEqual(baseline(m,p,raw,a,v,path).status,
                                         "joint_trajectory_unsupported")
                        out = read(m,p,raw,a,v,path)
                        self.assertEqual(out.status,"inferred_alternatives")
                        self.assertTrue(current(m,p,raw,a,v,path,out))
                        self.assertFalse(out.execution_permitted)
                        for branch,pair in zip(out.branches,pairs,strict=True):
                            self.assertEqual(branch.dependence,"unknown")
                            self.assertEqual(branch.mass,.5)
                            assert_components(self,branch.components,target(dict(zip(AXES,pair)),path,maps))
                        results.append(out)
                    for x,y in zip(results[0].marginals,results[1].marginals,strict=True):
                        self.assertEqual(x[0],y[0])
                        np.testing.assert_allclose(x[1],y[1],atol=1e-10,rtol=0.)
                    self.assertNotEqual(results[0].branches,results[1].branches)

    def test_refused_mass_never_renormalized(self):
        w,a,v,m,p,_ = setup(9621,256)
        raw = alt(w.queries["held-0"],[(P,P),((0.,0.,1.),Q)],masses=(.25,.75))
        out = read(m,p,raw,a,v,PATHS[0])
        self.assertEqual(out.status,"alternative_refused")
        self.assertEqual([x.status for x in out.branches],["inferred","incompatible_cue"])
        self.assertEqual([x.mass for x in out.branches],[.25,.75])
        self.assertFalse(out.marginals)
        self.assertTrue(all(not b.components for b in out.branches))
        self.assertEqual(decode(out.navigation)["read"]["facts"]["evidence"]["status"],"observed")

    def test_ood_uncertain_unknown_relation_and_stale(self):
        w,a,v,m,p,_=setup(9631,256)
        raw=alt(w.queries["held-0"],[(P,P),(Q,Q)])
        good=read(m,p,raw,a,v,PATHS[0])
        ood=read(m,p,raw,a,np.full(64,1000.),PATHS[0])
        self.assertEqual(ood.status,"unknown")
        self.assertFalse(ood.branches)
        self.assertEqual(decode(ood.navigation)["read"]["facts"],decode(good.navigation)["read"]["facts"])
        bad=read(m,p,alt(w.queries["held-0"],[(P,P),(Q,Q)],uncertain=True),a,v,PATHS[0])
        self.assertFalse(bad.marginals)
        self.assertFalse(any(b.components for b in bad.branches))
        unknown=read(m,p,raw,a,v,("absent",))
        self.assertTrue(all(b.status=="unknown_relation" and b.failed_step==1 for b in unknown.branches))
        w.body.write(report("obs-held-0","red","held-0",{k:P for k in AXES},2),expected_prior=1)
        self.assertEqual(read(m,p,raw,a,v,PATHS[0]).status,"stale")
        self.assertFalse(current(m,p,raw,a,v,PATHS[0],good))
        conflict=read(m.refresh(),p,raw,a,v,PATHS[0])
        self.assertFalse(conflict.marginals)
        self.assertFalse(any(b.components for b in conflict.branches))

    def test_m_only_counterfactual_without_operator_update(self):
        w,a,v,m,p,maps=setup(9643,512)
        raw=alt(w.queries["held-0"],[(P,P),(Q,Q)])
        path=PATHS[0]
        before=read(m,p,raw,a,v,path)
        protected=w.queries["held-1"]
        old_protected=baseline(m,p,protected,a,v,path)
        frozen=Memory.acquire(KnowledgeBody.loads(w.body.dumps()),("sense",),width=m.width,seed=m.seed)
        frozen_before=read(frozen,p,raw,a,v,path)
        # Independent witnesses revise one facet to a vertex. One parse is
        # incompatible; no branch mass may magically transfer to the survivor.
        for g in ("red","blue"):
            w.body.write(report("obs-held-0",g,"held-0",{AXES[0]:P,AXES[1]:MIX},2),expected_prior=1)
        fresh=m.refresh()
        after=read(fresh,p,raw,a,v,path)
        self.assertEqual(after.theta,before.theta)
        self.assertEqual(after.atlas,before.atlas)
        self.assertEqual(after.packet_sha,before.packet_sha)
        self.assertNotEqual(after.memory,before.memory)
        self.assertEqual(after.status,"alternative_refused")
        self.assertEqual(read(frozen,p,raw,a,v,path),frozen_before)
        x,y=decode(old_protected.trajectory),decode(baseline(fresh,p,protected,a,v,path).trajectory)
        self.assertEqual(x["facts"],y["facts"])
        for (k,v1),(l,v2) in zip(x["inferred"],y["inferred"],strict=True):
            self.assertEqual(k,l)
            np.testing.assert_allclose(v1,v2,atol=1e-10,rtol=0.)

    def test_single_compatibility_and_corrupt_generation(self):
        w,a,v,m,p,_=setup(9621,256)
        q=w.queries["held-0"]
        self.assertEqual(read(m,p,q,a,v,PATHS[0]),baseline(m,p,q,a,v,PATHS[0]))
        bad=replace(m,pages=(Page(m.pages[0].slots,bytes(len(m.pages[0].signal))),*m.pages[1:]))
        self.assertEqual(read(bad,p,alt(q,[(P,P),(Q,Q)]),a,v,PATHS[0]).status,"interference")

if __name__=="__main__":
    unittest.main()
