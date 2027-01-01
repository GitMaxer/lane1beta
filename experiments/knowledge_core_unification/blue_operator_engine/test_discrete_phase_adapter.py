import unittest
from dataclasses import fields
import numpy as np
from .engine import KnowledgeFrame,OperatorBank,ZonePage,Program,Phase,Join,Cost
from .canonical_operator_paths import GridTransform
from .discrete_phase_adapter import (DiscretePhaseReader,DiscreteWork,DiscreteBudget,ExactGridField,cartesian_apply,PinnedDiscreteSession,event_sha)
from .phasors import PhasePermutation,SpikeEvents,decode_events,pack_complex,encode_events,unpack_real
from .query_session import StaleSession
from .work_budget import WorkBudget,BudgetExceeded


def budgets(*quotes):
    return (WorkBudget({f.name:max(getattr(q.numeric,f.name)for q in quotes)for f in fields(Cost)}),
            DiscreteBudget({f.name:max(getattr(q.discrete,f.name)for q in quotes)for f in fields(DiscreteWork)}))


def cert(frame,field,e):return ExactGridField(frame,field,e,DiscreteBudget.from_quote(DiscreteWork(decode_phase_terms=e.count,decode_amplitude_terms=e.count if e.amplitude_bits else 0,certificate_compare_reals=2*e.shape[-1])))


def fixture(quarter=True):
    rng=np.random.default_rng(41119);f=KnowledgeFrame(rng.normal(size=64));n=12;p=rng.permutation(n);sh=rng.integers(0,4,n)*8 if quarter else rng.integers(0,32,n)
    a=GridTransform(p,sh,32);b=GridTransform(rng.permutation(n),rng.integers(0,4,n)*8 if quarter else rng.integers(0,32,n),32)
    ops={'A':a,'B':b,'Ai':a.inverse(),'Bi':b.inverse()};bank=OperatorBank({k:v.phase_operator()for k,v in ops.items()},{});pages=[]
    for i,word in enumerate((('A','Ai'),('B','Bi'),('A','B'),('B','A'),('A','B','Bi','Ai'))):
        src='object';steps=[]
        for j,k in enumerate(word):dst=f't{j}';steps.append(Phase(src,dst,k));src=dst
        pages.append(ZonePage(Program(f'p{i}',tuple(steps),src),rng.normal(size=(24,4)),normalize_output=i%2==0))
    rd=DiscretePhaseReader(bank,f,pages,ops,{k:1 for k in ops},max_depth=8,max_program_cost=8,max_read_program_cost=32)
    return f,rd


class DiscreteAdapterTests(unittest.TestCase):
    def test_exact_cartesian_arbitrary_amplitude_and_signed_zero(self):
        x=np.array([-0.,0.,1.3,-4.2,0.,-0.,8.81,.32]);a=GridTransform([2,0,3,1],[8,16,24,0],32);b=GridTransform([1,3,0,2],[24,8,0,16],32)
        seq=cartesian_apply(b,cartesian_apply(a,x));out=cartesian_apply(a.then(b),x)
        self.assertEqual(seq.tobytes(),out.tobytes());self.assertEqual(cartesian_apply(a.then(b).inverse(),out).tobytes(),x.tobytes())
    def test_cartesian_page_parity_and_cost(self):
        f,r=fixture();g=np.ones(5)/5;a=r.quote(f,g,mode='cartesian',execution='composed');b=r.quote(f,g,mode='cartesian',execution='sequential');wb,db=budgets(a,b)
        x=r.read(f,g,wb,db,mode='cartesian',execution='composed');y=r.read(f,g,wb,db,mode='cartesian',execution='sequential')
        self.assertEqual(x.values.tobytes(),y.values.tobytes());self.assertEqual(x.frame_identity,f.identity);self.assertEqual(x.program_cost_total,y.program_cost_total)
        self.assertEqual(x.receipts[0].numeric_id,x.receipts[1].numeric_id);self.assertTrue(x.receipts[1].numeric_cache_hit);self.assertNotEqual(x.receipts[0].ordered_path,x.receipts[1].ordered_path)
        self.assertEqual(x.receipts[0].output_sha256,y.receipts[0].output_sha256);self.assertNotEqual(x.receipts[2].canonical_sha256,x.receipts[3].canonical_sha256)
        self.assertLess(x.costs.phase_channels,y.costs.phase_channels)
        self.assertLess(np.linalg.norm(x.values-r.reference.read(f,g).values),1e-12)
    def test_event_grid_exact_and_amplitudes(self):
        f,r=fixture(False);e=SpikeEvents((12,),32,np.array([0,2,4,9]),np.array([2,5,7,13]),5,np.array([1,3,12,31]),1.)
        raw=f.h.copy();raw[:24]=pack_complex(decode_events(e));ff=KnowledgeFrame(raw);c=cert(ff,'object',e);g=np.ones(5)/5
        a=r.quote(ff,g,mode='event',execution='composed',certificates={'object':c});b=r.quote(ff,g,mode='event',execution='sequential',certificates={'object':c});wb,db=budgets(a,b)
        x=r.read(ff,g,wb,db,mode='event',certificates={'object':c});y=r.read(ff,g,wb,db,mode='event',execution='sequential',certificates={'object':c})
        self.assertEqual(x.values.tobytes(),y.values.tobytes());self.assertEqual([a.event_sha256 for a in x.receipts],[b.event_sha256 for b in y.receipts])
        self.assertEqual(x.receipts[0].event_sha256,event_sha(e));self.assertEqual(x.receipts[1].event_sha256,event_sha(e))
        erased=SpikeEvents(e.shape,e.bins,e.indices,e.time_bins)
        with self.assertRaises(ValueError):cert(ff,'object',erased)
        with self.assertRaises(ValueError):cert(f,'object',e)
    def test_phase_only_exact_when_input_really_unit_amplitude(self):
        f,r=fixture(False);e=SpikeEvents((12,),32,np.array([0,5,11]),np.array([3,5,9]));raw=f.h.copy();raw[:24]=pack_complex(decode_events(e));ff=KnowledgeFrame(raw)
        c=cert(ff,'object',e);g=np.ones(5)/5;q=r.quote(ff,g,mode='event',certificates={'object':c});z=r.read(ff,g,*budgets(q),mode='event',certificates={'object':c})
        self.assertEqual(z.receipts[0].event_sha256,event_sha(e));self.assertEqual(z.discrete_work.decode_amplitude_terms,0)

    def test_raw_offgrid_refusal_or_byte_exact_float_fallback(self):
        f,r=fixture(False);g=np.ones(5)/5
        with self.assertRaises(ValueError):r.quote(f,g,mode='event')
        q=r.quote(f,g,mode='auto',allow_fallback=True);wb,db=budgets(q);x=r.read(f,g,wb,db,mode='auto',allow_fallback=True);ref=r.reference.read(f,g)
        self.assertEqual(x.mode,'continuous');self.assertEqual(x.values.tobytes(),ref.values.tobytes());self.assertEqual(x.costs,ref.costs)
        self.assertEqual(x.discrete_work,DiscreteWork());self.assertEqual(x.receipts,())
    def test_preflight_budget_and_scope(self):
        f,r=fixture();g=np.ones(5)/5;q=r.quote(f,g,mode='cartesian');wb,db=budgets(q)
        bad=dict(db.caps);bad['compose_additions']=0
        before=r._segment
        with self.assertRaises(BudgetExceeded):r.read(f,g,wb,DiscreteBudget(bad),mode='cartesian')
        self.assertEqual(r._segment,before)
        a=r.read(f,g,wb,db,mode='cartesian');q2=r.quote(f,g,mode='cartesian');b=r.read(f,g,*budgets(q2),mode='cartesian')
        self.assertNotEqual(a.receipts[0].scope,b.receipts[0].scope);self.assertFalse(b.receipts[0].numeric_cache_hit)
        self.assertEqual(a.values.tobytes(),b.values.tobytes())
    def test_effectful_or_continuous_declaration_refused(self):
        f,r=fixture();bank=r.bank;pages=list(r.pages);pg=ZonePage(Program('join',(Join(('object','relation'),'z'),),'z'),np.ones((48,4)))
        with self.assertRaises(ValueError):DiscretePhaseReader(bank,f,[pg],r.declarations,r.operator_costs,max_depth=8,max_program_cost=8,max_read_program_cost=16)
        bad=dict(r.declarations);bad['A']=GridTransform.identity(12,32)
        with self.assertRaises(ValueError):DiscretePhaseReader(bank,f,pages,bad,r.operator_costs,max_depth=8,max_program_cost=8,max_read_program_cost=16)
    def test_generation_and_session_invalidation(self):
        f,r=fixture();g=np.ones(5)/5;q=r.quote(f,g,mode='cartesian');wb,db=budgets(q);o=object();e=object();s=PinnedDiscreteSession(r,o,e,'q',f,10)
        a=s.read(o,e,'q',f,10,g,wb,db,mode='cartesian');s.boundary('native_tick');b=s.read(o,e,'q',f,11,g,wb,db,mode='cartesian');self.assertNotEqual(a.receipts[0].scope,b.receipts[0].scope)
        s.boundary('authority');self.assertRaises(StaleSession,s.read,o,e,'q',f,12,g,wb,db,mode='cartesian')
        r.model_handle.revise(r.reference,1);self.assertRaises(StaleSession,r.quote,f,g,mode='cartesian')
    def test_aggregate_cost_budget(self):
        f,r=fixture();r.max_read_program_cost=1
        self.assertRaises(StaleSession,r.quote,f,np.ones(5)/5,mode='cartesian')
        r2=DiscretePhaseReader(r.bank,f,r.pages,r.declarations,r.operator_costs,max_depth=8,max_program_cost=8,max_read_program_cost=2)
        self.assertRaises(BudgetExceeded,r2.quote,f,np.ones(5)/5,mode='cartesian')

if __name__=='__main__':unittest.main()
