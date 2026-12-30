"""Whole correlated alternatives over actual Wave14 A/B M and frozen Theta."""
import unittest
from dataclasses import replace
import numpy as np
from ..hkb.alternatives import VERSION
from ..hkb.bound_world import HOME, PATHS, world, calibration, report, target
from ..hkb.contract import LABELS, decode, encode
from ..hkb.superposition import Memory
from ..hkb.trajectory import freeze, travel
from ..hmce.vsa2_projector.atlas_benchmark import World
from ..hmce.vsa2_projector.semantic_atlas import Catalog
from ..global_merge.unified_read import read as old_read
from .local_refresh import Snapshot, refresh
from .correlated_trajectory import read,current


def alternative(w, who, vertices, dep="unknown"):
    root=decode(w.queries[who]);root["version"]=VERSION
    root.pop("micro");root.pop("levels")
    axes=tuple(sorted(w.states[who])[:2])
    for i in axes:root["cue64"][i]=1.
    root["alternatives"]=[]
    for j,pair in enumerate(vertices):
        root["alternatives"].append(dict(id=f"parse-{j}",mass=1/len(vertices),
            dependence=dep,micro={LABELS[i]:list(p) for i,p in zip(axes,pair,strict=True)},
            levels={LABELS[i]:(i*7+1)%64 for i in axes}))
    return root,axes


P=(1.,0.,0.); Q=(0.,1.,0.); SOFT=(.5,.5,0.)


def destinations(axes,path,maps):
    out=[]
    for a in axes:
        for op in path:a=maps[op][a][0]
        out.append(LABELS[a])
    return tuple(out)


class CorrelatedTrajectoryTests(unittest.TestCase):
    def fixtures(self,seed,width=256):
        s=World(seed);s.ctx=HOME[1];a=Catalog("correlated-m")
        a.birth(s.ctx,s.obs(s.x(0,128)),s.obs(s.x(0,48)),s.obs(s.x(4,48)))
        w=world(seed,8);v=s.x(0,1)[0]
        m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
        cal,maps,_=calibration(seed);p=freeze(cal,HOME,("a","b"))
        return w,m,p,a,v,maps

    def test_equal_marginals_distinct_joint_trajectories(self):
        for seed in (17601,17609,17623):
            for width in (256,512):
                w,m,p,a,v,maps=self.fixtures(seed,width)
                who="held-1" # Dirichlet state: all poles supported.
                for path in PATHS:
                    c,axes=alternative(w,who,[(P,P),(Q,Q)])
                    d,_=alternative(w,who,[(P,Q),(Q,P)])
                    r0=read(m,p,encode(c),a,v,path);r1=read(m,p,encode(d),a,v,path)
                    self.assertEqual((r0.status,r1.status),("inferred","inferred"))
                    x,y=destinations(axes,path,maps)
                    for key in (x,y):
                        np.testing.assert_allclose(r0.marginal(key),r1.marginal(key),atol=1e-10)
                    j0,j1=np.asarray(r0.pair(x,y)),np.asarray(r1.pair(x,y))
                    self.assertAlmostEqual(float(np.abs(j0-j1).sum()),2.,places=10)
                    # Independent oracle: external generator permutes each pole.
                    for frame,choices in ((r0,[(P,P),(Q,Q)]),(r1,[(P,Q),(Q,P)])):
                        truth=np.zeros((3,3))
                        for pp in choices:
                            state=dict(zip(axes,pp,strict=True))
                            t=target(state,path,maps)
                            truth+=.5*np.outer(t[LABELS.index(x)],t[LABELS.index(y)])
                        np.testing.assert_allclose(frame.pair(x,y),truth,atol=1e-10)
                    self.assertEqual(old_read(m,p,encode(c),a,v,path).status,
                                     "joint_trajectory_unsupported")
                    self.assertTrue(current(m,p,encode(c),a,v,path,r0))
                    self.assertFalse(decode(r0.wire())["execution_permitted"])

    def test_unknown_dependence_and_failed_branch(self):
        w,m,p,a,v,maps=self.fixtures(17627)
        path=PATHS[0];who="held-1"
        q,axes=alternative(w,who,[(SOFT,SOFT)])
        x,y=destinations(axes,path,maps)
        r=read(m,p,encode(q),a,v,path)
        self.assertEqual(r.status,"inferred");self.assertIsNone(r.pair(x,y))
        q["alternatives"][0]["dependence"]="independent"
        indep=read(m,p,encode(q),a,v,path)
        self.assertIsNotNone(indep.pair(x,y))
        rest=tuple(sorted(set(w.states[who])-set(axes)))
        rx,ry=destinations(rest,path,maps)
        self.assertIsNone(indep.pair(rx,ry))
        q,_=alternative(w,who,[(P,P),(Q,Q)])
        q["alternatives"][1]["levels"][LABELS[axes[0]]]+=1
        r=read(m,p,encode(q),a,v,path)
        self.assertEqual(r.status,"uncertain");self.assertEqual(r.branches,())
        self.assertEqual(r.refusals,(("parse-1","incompatible_cue"),))
        self.assertIsNone(r.marginal(x))

    def test_mutable_memory_and_stale_or_corrupt_theta(self):
        w,m,p,a,v,maps=self.fixtures(17639)
        q,axes=alternative(w,"held-1",[(P,P),(Q,Q)])
        raw=encode(q);path=PATHS[0]
        prior=read(m,p,raw,a,v,path)
        self.assertTrue(current(m,p,raw,a,v,path,prior))
        broken=replace(p,laws=tuple(reversed(p.laws)))
        self.assertFalse(broken.content_current())
        self.assertEqual(read(m,broken,raw,a,v,path).status,"interference")
        self.assertEqual(travel(m,broken,w.queries["held-1"],path).status,"interference")
        snap=Snapshot.capture(m)
        w.body.write(report("obs-held-1","red","held-1",w.states["held-0"],1),expected_prior=0)
        self.assertEqual(read(m,p,raw,a,v,path).status,"stale")
        self.assertFalse(current(m,p,raw,a,v,path,prior))
        t=read(refresh(snap).snapshot.memory,p,raw,a,v,path)
        self.assertEqual(t.status,"uncertain");self.assertFalse(t.branches)
        self.assertEqual(t.theta,prior.theta)
        self.assertFalse(decode(t.wire())["execution_permitted"])
        self.assertEqual(read(refresh(snap).snapshot.memory,p,raw,a,np.full(64,1000.),path).status,"unknown")


if __name__=="__main__":
    unittest.main()
