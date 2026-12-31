"""Admission-only seals for source-qualified derived geometry and search.

Tests public dataclass replacement with valid recomputed digests, not arbitrary
private mutation. Witness bytes remain authoritative; candidate search must read
a memory issued by actual source refresh.
"""
import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ..hkb.bound_world import HOME,ROLES
from ..hkb.body import KnowledgeBody
from . import coupled
from . import manifold as mf
from .coupled_world import calibration,held
from .manifold_world import calibration as mc,held as mh,write
from .memory import TangentMemory
from .content import search
from .test_content import cue
from .orthogonal import synthesize

class DerivedIssuance(unittest.TestCase):
    def test_rehashed_chart_cannot_erase_calibration_groups(self):
        chart=mf.fit(mc(9801),HOME,"sense")
        changed=replace(chart,groups=())
        changed=replace(changed,digest=changed.computed())
        self.assertEqual(changed.digest,changed.computed())
        self.assertFalse(changed.current())
        self.assertFalse(replace(chart).current())
        b,states,_=mh(9801,4)
        owner=KnowledgeBody("overlap-test",[*states,"sensor"],{"sense":ROLES})
        for who,state in states.items():
            write(owner,who,state,groups=chart.groups[:2] if who=="held-0" else None)
        good=mf.ManifoldMemory.acquire(owner,("sense",),(chart,))
        self.assertEqual(good.allocation()["compressed"],3)
        with self.assertRaises(ValueError):
            mf.ManifoldMemory.acquire(owner,("sense",),(changed,))

    def test_rehashed_coupled_program_never_infers(self):
        cal,_,_=calibration(9671);p=coupled.freeze(cal,HOME,("a","b"))
        op=p.operators[0];co=op.outputs[0];term=co.terms[0]
        changed=replace(p,operators=(replace(op,outputs=(
            replace(co,terms=(replace(term,permutation=(term.permutation+1)%6),)+co.terms[1:]),
        )+op.outputs[1:]),)+p.operators[1:])
        changed=replace(changed,digest=sha256(changed.packed()).hexdigest())
        self.assertEqual(changed.digest,sha256(changed.packed()).hexdigest())
        self.assertFalse(changed.current());self.assertFalse(changed.content_current())
        self.assertFalse(replace(p).current())
        b,states,q=held(9671,4);m=TangentMemory.acquire(b,("sense",))
        good=coupled.read(m,p,q["held-0"],(op.name,))
        bad=coupled.read(m,changed,q["held-0"],(op.name,))
        self.assertEqual(good[0],"inferred")
        self.assertEqual(bad[0],"stale")
        self.assertEqual(good[1],bad[1]);self.assertIsNone(bad[2])

    def test_rehashed_memory_coefficients_cannot_select_candidate(self):
        chart=mf.fit(mc(9801),HOME,"sense")
        b,states,_=mh(9801,8)
        m=mf.ManifoldMemory.acquire(b,("sense",),(chart,))
        pg=m.pages[0];co=pg.coefficients(m.seed);n=pg.slots[0].count
        self.assertEqual(pg.slots[1].count,n)
        x=co.copy();x[:n],x[n:2*n]=co[n:2*n],co[:n]
        idx=mf._assignment(m.width,m.seed,mf._layout(pg.slots))
        badpage=mf.Page(pg.slots,synthesize(x,m.width,idx).astype("<f8").tobytes())
        pages=(badpage,)+m.pages[1:]
        forged=replace(m,pages=pages,generation=mf._digest(
            m.owner,m.predicates,m.width,m.seed,m.charts,pages,m.residual_limit))
        self.assertTrue(forged.current() and forged.content_current())  # geometric-only
        self.assertNotEqual(forged._validated_generation,forged.generation)
        label=pg.slots[0].key[5]
        args=(HOME,"sense","agent","patient",cue(states[label]))
        g=search(m,*args,min_margin=0.)
        h=search(forged,*args,min_margin=0.)
        self.assertEqual(g.status,"candidate_only");self.assertEqual(g.candidate,pg.slots[0].key)
        self.assertEqual(h.status,"interference");self.assertIsNone(h.candidate)
        repaired=forged.refresh()
        self.assertEqual(search(repaired,*args,min_margin=0.).candidate,g.candidate)

if __name__=="__main__":unittest.main()
