"""Rehashed syntactically valid in-span alteration must not change witnessed M."""
from dataclasses import replace
from hashlib import sha256
import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,calibration,HOME,PATHS
from experiments.knowledge_core_unification.hkb.superposition import Memory,Page,address,_directory,TOL
from experiments.knowledge_core_unification.hkb.contract import Query
from experiments.knowledge_core_unification.hkb.readplan import ReadPlan
from experiments.knowledge_core_unification.hkb.trajectory import freeze,travel

def altered_memory(m,key,change):
    page=next(p for p in m.pages if any(s.key==key for s in p.slots))
    slots=page.slots;report=page.unbind(m.seed);idx=0
    for slot in slots:
        if slot.key==key:break
        idx+=4*slot.mask.bit_count()
    facet,level,weights=report[key].rows[0];pole=int(np.argmax(weights));alt=(pole+1)%3
    design=page.design(m.seed);diff=np.zeros(design.shape[1],dtype=np.float64)
    if change=="ordinal":diff[idx+3]=(1 if level<63 else -1)/63.
    else:
        epsilon={"swap":1.0,"outside":2*TOL,"within":.2*TOL}[change]
        eps=min(epsilon,weights[pole]);diff[idx+pole]=-eps;diff[idx+alt]=eps
    changed=Page(slots,(page.vector+design@diff).astype("<f8").tobytes())
    pages=tuple(changed if p is page else p for p in m.pages)
    digest=sha256(_directory(m.owner,m.predicates,m.width,m.seed,pages))
    for p in pages:digest.update(p.signal)
    altered=replace(m,pages=pages,generation=digest.hexdigest())
    assert altered.current() and altered.content_current() and altered.generation!=m.generation
    recovered=altered.recover(key);assert recovered[0]=="recovered"
    return altered,recovered[1]

class PairedContentTests(unittest.TestCase):
    def test_source_content(self):
        cal,_,_=calibration(9413);theta=freeze(cal,HOME,("a","b"))
        for width in (256,512):
            w=world(9413,4);m=Memory.acquire(w.body,("sense",),width=width,seed=9413)
            q=w.queries["held-0"];key=address(Query.parse(q));plan=ReadPlan.compile(m,key)
            stock=travel(m,theta,q,PATHS[0]);self.assertEqual(stock.status,"inferred");original=m.recover(key)[1]
            for kind in ("swap","ordinal","outside","within"):
                altered,field=altered_memory(m,key,kind);self.assertNotEqual(field,original)
                self.assertEqual(plan.recover(altered,key)[0],"recovered")
                for reader in (None,plan):
                    r=travel(altered,theta,q,PATHS[0],plan=reader)
                    self.assertEqual(r.facts,stock.facts)
                    self.assertEqual(r.status,"inferred" if kind=="within" else "interference")
                self.assertEqual(travel(m,theta,q,PATHS[0]),stock)
