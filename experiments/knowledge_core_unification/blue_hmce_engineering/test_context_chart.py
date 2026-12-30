"""Context-local bridge lifecycle, detached source-witnessed controls."""
import dataclasses, unittest
import numpy as np
from typed_geometry import Observation,Span,AField,BField
from context_chart import ContextChartAtlas


def source(sid,ctx,label,value,rev=0,ident=None,role=None):
    ident=ident or sid
    parts=[ident,str(value),label,ctx]+([role]if role is not None else[])
    raw=' '.join(parts).encode()
    off=0;sp=[]
    for p in parts:
        n=len(p.encode());sp.append(Span(off,off+n));off+=n+1
    return Observation(sid,rev,raw,sp[0],(AField('measure',sp[1],-1.,1.),),
                       (BField('class',label,True,sp[2]),),sp[4]if role is not None else None,(sp[3],),())


def new_model(seed=13):
    return ContextChartAtlas(seed=seed,total_coefficients=2048,max_routes=2,shared_fraction=.25,
                             min_context_gain=.015,min_fit_groups=6,min_cal_groups=4,max_edges_per_dest=1,min_cal_gain=.05)


def add(m,w,ctx,reverse=False,random_world=False,role_law=False):
    for spl,n in [('fit',48),('cal',24)]:
        rng=np.random.default_rng(np.random.SeedSequence([m.seed,w,0 if spl=='fit'else 1,0 if ctx=='c0'else 1]))
        for i in range(n):
            x=i%4;role_idx=(i//4)%4
            v=(-.9,-.3,.3,.9)[role_idx if role_law else x]
            if reverse:v=-v
            if random_world:v=float(rng.uniform(-.95,.95))
            m.observe(source(f'w{w}-{ctx}-{spl}-{i}',ctx,f'b{x}',v,ident=f'entity-{w}-{ctx}-{spl}-{i}',
                             role=f'r{role_idx}'if role_law else None),spl,window=w)


def ready(seed=13):
    m=new_model(seed)
    for w in range(2):
        add(m,w,'c0');add(m,w,'c1',True);m.fit(w)
    return m


class ContextTest(unittest.TestCase):
    def test_requires_two_independent_windows_and_idempotent(self):
        m=new_model();add(m,0,'c0');add(m,0,'c1',True)
        s=m.fit(0)
        self.assertEqual(s['active_routes'],0)
        self.assertEqual(m.fit(0),s)
        add(m,1,'c0');add(m,1,'c1',True);s=m.fit(1)
        self.assertEqual(s['active_routes'],2)
        self.assertEqual(sum(r['event']=='admitted'for r in s['events']),2)

    def test_context_alias_sham_and_identity(self):
        m=ready();o=source('held','c0','b1',-.3,ident='cat')
        c=m.encode(o);r=m.encode(o,mode='route_sham')
        self.assertNotEqual(c.actual_chart,r.actual_chart)
        self.assertNotEqual(c.chart_sha,r.chart_sha)
        self.assertEqual(c.route_status,'qualified_context')
        self.assertEqual(r.route_status,'matched_capacity_wrong_route')
        self.assertTrue(np.array_equal(c.typed[:20],r.typed[:20]))
        x=np.random.default_rng(42).normal(size=64).astype(np.float32)
        a=m.encode(o,base_query=x);b=m.encode(o,base_query=x,mode='route_sham')
        self.assertAlmostEqual(a.angle,b.angle,places=6)
        self.assertAlmostEqual(a.norm,b.norm,places=6)

    def test_exact_context_noninterference(self):
        m=ready();o=source('held','c0','b1',-.3,ident='cat')
        before=m.encode(o);snapshot=m.chart_snapshot()['local'][before.actual_chart]
        add(m,2,'c1',False);m.fit(2)
        after=m.encode(o)
        self.assertEqual(before.chart_sha,after.chart_sha)
        self.assertEqual(before.geometry.digest,after.geometry.digest)
        self.assertEqual(before.geometry.vector_bytes,after.geometry.vector_bytes)
        self.assertEqual(snapshot,m.chart_snapshot()['local'][before.actual_chart])

    def test_unknown_context_abstains_exact_native(self):
        m=ready();o=source('held','unknown','b1',.3)
        x=np.random.default_rng(42).normal(size=64).astype(np.float32)
        r=m.encode(o,base_query=x)
        self.assertEqual(r.route_status,'unknown_context_abstain')
        self.assertEqual(r.geometry.vector_bytes,x.tobytes())
        self.assertEqual(r.angle,0.)

    def test_revision_quarantines_only_touched_route(self):
        m=ready()
        a=source('held0','c0','b1',-.3);b=source('held1','c1','b1',.3)
        ra=m.encode(a);rb=m.encode(b)
        m.observe(source('w1-c1-fit-0','c1','b0',.2,rev=1,ident='changed'),'fit',window=2)
        with self.assertRaises(ValueError):m.encode(b)
        m.fit(2)
        self.assertEqual(m.encode(a).chart_sha,ra.chart_sha)
        x=np.ones(64,np.float32)
        rb2=m.encode(b,base_query=x)
        self.assertEqual(rb2.route_status,'stale_context_abstain')
        self.assertEqual(rb2.geometry.vector_bytes,x.tobytes())
        self.assertTrue(any(z['event']=='quarantined'for z in m.summary()['events']))

    def test_support_source_revocation(self):
        m=ready();a=source('held0','c0','b1',-.3)
        c=m.encode(a);m.revoke('w1-c0-fit-0',0,window=2);m.fit(2)
        self.assertEqual(m.encode(a).route_status,'stale_context_abstain')
        self.assertNotEqual(m.encode(a).chart_sha,c.chart_sha)

    def test_source_revision_not_independent_and_split(self):
        m=new_model();add(m,0,'c0');add(m,0,'c1',True);m.fit(0)
        # Reused source revision and FIT/CAL conflicts refused.
        late=source('w0-c0-fit-0','c0','b0',-.9,ident='late')
        with self.assertRaises(ValueError):m.observe(late,'fit',window=1)
        with self.assertRaises(ValueError):m.observe(dataclasses.replace(late,revision=1),'cal',window=1)

    def test_budget_and_exact_storage_receipts(self):
        m=ready();s=m.summary()
        self.assertLessEqual(s['contextual_parameters'],s['total_budget'])
        self.assertLessEqual(s['global_parameters'],s['total_budget'])
        self.assertEqual(s['storage']['contextual_active_fp64_bytes'],8*s['contextual_parameters'])
        self.assertGreaterEqual(s['storage']['all_experimental_map_bytes'],s['storage']['contextual_active_fp64_bytes'])
        before=m.chart_snapshot()
        m.encode(source('held','c0','b1',-.3))
        self.assertEqual(before,m.chart_snapshot())
        self.assertFalse(before['execution_permitted'])

    def test_random_world_does_not_admit_routes(self):
        m=new_model()
        for w in range(3):
            add(m,w,'c0',random_world=True);add(m,w,'c1',random_world=True);m.fit(w)
        self.assertEqual(m.summary()['active_routes'],0)

    def test_two_independent_failed_windows_retire(self):
        m=ready();o=source('held','c1','b1',.3)
        self.assertEqual(m.encode(o).route_status,'qualified_context')
        add(m,2,'c1',random_world=True);s=m.fit(2)
        self.assertEqual(m.encode(o).route_status,'qualified_context')
        add(m,3,'c1',random_world=True);s=m.fit(3)
        self.assertNotEqual(m.encode(o).route_status,'qualified_context')
        self.assertTrue(any(x['event']=='retired'for x in s['events']))

    def test_topology_change_requires_second_window(self):
        m=ready();o=source('held','c1','b1',.3,role='r1')
        first=m.encode(o).chart_sha
        add(m,2,'c0',role_law=True);add(m,2,'c1',True,role_law=True);s=m.fit(2)
        self.assertEqual(m.encode(o).chart_sha,first)
        add(m,3,'c0',role_law=True);add(m,3,'c1',True,role_law=True);s=m.fit(3)
        self.assertNotEqual(m.encode(o).chart_sha,first)
        self.assertTrue(any(x['event']=='replaced_topology'for x in s['events']))

if __name__=='__main__':unittest.main(verbosity=2)
