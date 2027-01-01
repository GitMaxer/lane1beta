import unittest
from dataclasses import replace
import numpy as np
from .budget_pages import BudgetMemory,_allocate,_digest,_choices,_geometry
from .bound_world import world,record,read_packet
from .body import KnowledgeBody
from .contract import Query
from .superposition import Slot,address,values
from .budget_pages_benchmark import make
from .hybrid_benchmark import key,flat


class BudgetPageTests(unittest.TestCase):
    def test_exact_budget_and_refusal(self):
        w=world(29101,6)
        with self.assertRaisesRegex(ValueError,'budget'):
            BudgetMemory.acquire(w.body,('sense',),budget=2000)
        m=BudgetMemory.acquire(w.body,('sense',),budget=6000)
        self.assertLessEqual(m.allocation()['total'],6000)
        for packet in w.queries.values():
            self.assertEqual(m.recover(address(Query.parse(packet)))[0],'recovered')
        self.assertFalse(m.read_frame(next(iter(w.queries.values())))['execution_permitted'])

    def test_plan_proof_and_field_independent(self):
        slots=tuple(Slot(('lab','ctx',7,'sense','agent',f'a{i}','patient'),(1<<(2+i))-1,'0'*64) for i in range(7))
        k=('lab',7,'sense','agent','patient')
        alternate=tuple(replace(s,proof='1'*64) for s in slots)
        x=_allocate({k:slots},29111,10000);y=_allocate({k:alternate},29111,10000)
        layout=lambda plan:[(p.width,p.mode,[s.key for s in p.slots],p.work,p.condition,p.cost) for p in plan]
        self.assertEqual(layout(x),layout(y))
        self.assertTrue(all(c.condition<=32 for c in x))

    def test_stale_selective_unchanged_bucket_and_corruption(self):
        b,states,places,receipts=make(29117,'sparse_skew')
        m=BudgetMemory.acquire(b,('sense',),budget=26000)
        old_archive=[p for p in m.blocks if p.slots[0].key[0]=='archive']
        who='datum-02';state={j:tuple(reversed(p)) for j,p in states[who].items()}
        record(b,'obs-'+who,who,state,revision=1,place=places[who])
        self.assertEqual(m.recover(key(who,places[who]))[0],'stale')
        n=m.refresh()
        self.assertTrue(all(any(x is y for y in n.blocks) for x in old_archive))
        for q,f in flat(b,[key(w,places[w]) for w in states]).items():
            np.testing.assert_allclose(values(n.recover(q)[1]),values(f),atol=1e-8)
        bad=bytearray(n.blocks[0].signal);bad[5]^=1;pieces=(replace(n.blocks[0],signal=bytes(bad)),*n.blocks[1:]);fake=replace(n,blocks=pieces,generation=_digest(n,pieces))
        self.assertEqual(fake.recover(n.blocks[0].slots[0].key)[0],'interference')
        self.assertTrue(fake.refresh().content_current())

    def test_dense_has_explicit_valid_layout(self):
        slot=Slot(('lab','ctx',7,'sense','agent','dense','patient'),(1<<64)-1,'0'*64)
        candidates=tuple(_choices((slot,),29201))
        self.assertTrue(candidates)
        self.assertTrue(any(c.width==256 and c.mode=='bound' for c in candidates))
        self.assertTrue(any(c.width==512 and c.mode=='hybrid' for c in candidates))

    def test_budget_forces_mixed_widths_on_real_source(self):
        b=KnowledgeBody('budget-forced',['wide-a','wide-b','wide-c','small','sensor'],{'sense':('agent','patient')})
        keys=[];rng=np.random.default_rng(29201)
        for i,who in enumerate(('wide-a','wide-b','wide-c','small')):
            place=('lab' if i<3 else 'archive','ctx',7)
            n=31 if i<3 else 1
            state={int(j):(.2,.3,.5) for j in rng.choice(64,n,replace=False)}
            record(b,'obs-'+who,who,state,place=place);keys.append(key(who,place))
        m=BudgetMemory.acquire(b,('sense',),budget=7500,seed=29201)
        self.assertEqual(m.allocation()['width256'],1)
        self.assertEqual(m.allocation()['width512'],1)
        self.assertLessEqual(m.allocation()['total'],7500)
        for k,f in flat(b,keys).items():np.testing.assert_allclose(values(m.recover(k)[1]),values(f),atol=1e-8)
        with self.assertRaisesRegex(ValueError,'budget'):
            BudgetMemory.acquire(b,('sense',),budget=6000,seed=29201)

    def test_budget_refusal_after_source_growth_is_stale(self):
        w=world(29203,2,reserved=('new',));m=BudgetMemory.acquire(w.body,('sense',),budget=3400,optimize='memory')
        before=m.generation
        record(w.body,'obs-new','new',{j:(.2,.3,.5) for j in range(64)},place=('other','ctx',7))
        with self.assertRaisesRegex(ValueError,'budget'):
            m.refresh()
        self.assertEqual(m.generation,before)
        self.assertEqual(m.recover(address(Query.parse(w.queries['held-0'])))[0],'stale')

if __name__=='__main__':unittest.main()
