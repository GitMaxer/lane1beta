import gc
import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .reading import LocalPhaseChart, code_from64, _cos
from .role_screen import PreparedRoleSession,role_bounds
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


class RoleScreenTests(unittest.TestCase):
    def test_exact_parity_masks_zones_thresholds_and_intervals(self):
        comparisons=0;intervals=0
        for width,roles in ((256,(24,24,16)),(512,(16,32,16))):
            b,rng=make_bank(seed=930+width,width=width,n=100,roles=roles);pin=b.fingerprint()
            s=PreparedRoleSession(b,max_prepared_bytes=100*(64*8+3*4));first=b.pages[0].code;full=activation(b,first);screens=[s.prepare_role(i,first,full) for i in range(3)]
            self.assertEqual(s.prepared_bytes,100*(64*8+3*4));self.assertEqual(sum(p.build_source_bytes for p in screens),100*64*4)
            chart=LocalPhaseChart.gaussian(b.layout,2,seed=522)
            for i in range(15):
                c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in b.pages[i].code.fields]);a=activation(b,c,2+i%3)
                for role,screen in enumerate(screens):
                    for threshold,limit in ((-.2,1),(.12,2),(.35,None)):
                        kw={'zones':a.zones[:1]} if i%3==0 else {}
                        if i%5==0:kw.update(chart=chart,delta=[.1,-.3],phase_roles=('object','context'))
                        p=s.read_screened(screen,c,a,threshold=threshold,limit=limit,**kw)
                        d=s.read(c,a,active=(role,),threshold=threshold,limit=limit,progressive=False,**kw)
                        self.assertEqual(records(p.receipt),records(d));self.assertEqual(p.receipt.certified_global_topk,d.certified_global_topk)
                        s.qualify_results(p.receipt,d);comparisons+=1
                        self.assertLessEqual(p.stats.rows_exact,p.stats.rows_screened)
                    q=c.fields[role];qn=np.linalg.norm(q)
                    for block in screen.blocks:
                        ap,lo,hi,err=role_bounds(block,q)
                        exact=np.array([_cos(q,p.payload[b.layout.slices[role]],qn) for p in block.pages])
                        self.assertTrue(np.all(lo<=exact));self.assertTrue(np.all(exact<=hi));self.assertTrue(np.all(np.abs(ap-exact)<=err+1e-14));intervals+=len(exact)
            self.assertEqual(pin,b.fingerprint())
        self.assertEqual(comparisons,270);self.assertEqual(intervals,9000)

    def test_adversarial_near_tie_approximation_would_choose_wrong(self):
        rng=np.random.default_rng(76391);lay=Layout();q=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);v=q.fields[0];vn=np.linalg.norm(v)
        # Locate a true stock FP32 tie with distinct FP64 approximations.
        for _ in range(2000):
            base=rng.normal(size=lay.roles[0]);f1=q.replace('object',base);f2=q.replace('object',base+rng.normal(0,2e-8,size=base.shape))
            a,c=f1.fields[0],f2.fields[0]
            e1,e2=_cos(v,a,vn),_cos(v,c,vn)
            ap=lambda x:float(v.astype(float)@x.astype(float)/float(vn*np.linalg.norm(x)))
            z1,z2=ap(a),ap(c)
            if e1==e2 and abs(z1-z2)>1e-12:
                lower,higher=(f1,f2) if z1<z2 else (f2,f1);break
        else:self.fail('deterministic near tie not found')
        b=NativeKnowledgeCore(1,lay,capacity=2)
        for i,(name,code) in enumerate((('a-lower-approx',lower),('z-higher-approx',higher))):
            ac=activation(b,code);self.assertTrue(b.acquire(name,code,ac,Event(code.fingerprint,i+1,0,1,1,.95,True)))
        s=PreparedRoleSession(b,max_prepared_bytes=10000);ac=activation(b,q);p=s.prepare_role(0,q,ac)
        ap,lo,hi,err=role_bounds(p.blocks[0],v)
        self.assertEqual(p.blocks[0].pages[int(np.argmax(ap))].key,'z-higher-approx')
        screen=s.read_screened(p,q,ac,threshold=-1,limit=1)
        stock,_=b.recall(q,ac,active=(0,),threshold=-1,limit=1)
        self.assertEqual(screen.receipt.hits[0].page.key,'a-lower-approx');self.assertEqual(stock[0].page.key,'a-lower-approx')
        self.assertEqual(screen.stats.rows_exact,2)  # near tie cannot prune

    def test_randomized_fp32_near_ties_and_threshold_boundaries(self):
        comparisons=intervals=raw_disagreements=0
        for seed in range(9381,9393):
            rng=np.random.default_rng(seed);lay=Layout((16,32,16) if seed%2 else (24,24,16),512 if seed%2 else 256)
            b=NativeKnowledgeCore(1,lay,capacity=32,seed=seed)
            q=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);role=seed%3;base=rng.normal(size=lay.roles[role]);rn=ROLES[role]
            for i in range(32):
                c=q.replace(rn,base+rng.normal(0,10.**(-11+i%4),size=base.shape))
                a=activation(b,c);self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
            a=activation(b,q);s=PreparedRoleSession(b,max_prepared_bytes=100000);screen=s.prepare_role(role,q,a);block=screen.blocks[0]
            raw,lo,hi,err=role_bounds(block,q.fields[role]);qn=np.linalg.norm(q.fields[role]);exact=np.array([_cos(q.fields[role],p.payload[lay.slices[role]],qn) for p in block.pages])
            self.assertTrue(np.all(lo<=exact));self.assertTrue(np.all(exact<=hi));intervals+=len(exact)
            raw_order=sorted(range(len(raw)),key=lambda i:(-raw[i],block.pages[i].key));exact_order=sorted(range(len(raw)),key=lambda i:(-exact[i],block.pages[i].key))
            raw_disagreements+=int(raw_order[:2]!=exact_order[:2])
            t=float(np.median(exact))
            for threshold in (np.nextafter(t,-np.inf),t,np.nextafter(t,np.inf)):
                for limit in (1,2,7,None):
                    p=s.read_screened(screen,q,a,threshold=float(threshold),limit=limit).receipt;d=s.read(q,a,active=(role,),threshold=float(threshold),limit=limit,progressive=False)
                    self.assertEqual(records(p),records(d));comparisons+=1
        self.assertEqual(comparisons,144);self.assertEqual(intervals,384);self.assertGreater(raw_disagreements,0)

    def test_subnormal_cancellation_and_overflow_guard(self):
        lay=Layout();b=NativeKnowledgeCore(1,lay,capacity=4);rng=np.random.default_rng(976)
        q=HarmonicCode.from_fields(lay,[np.r_[1.,np.full(d-1,1e-39)] for d in lay.roles])
        fields=[np.r_[0.,1.,np.full(d-2,-1e-39)] for d in lay.roles]
        for i,code in enumerate((q,HarmonicCode.from_fields(lay,fields),HarmonicCode.from_fields(lay,[-f for f in fields]))):
            a=activation(b,code);self.assertTrue(b.acquire(f's{i}',code,a,Event(code.fingerprint,i+1,0,1,1,.95,True)))
        s=PreparedRoleSession(b,max_prepared_bytes=10000);a=activation(b,q);p=s.prepare_role(0,q,a)
        for t in (0.,-1.,1.,1e-38):
            x=s.read_screened(p,q,a,threshold=t,limit=None).receipt;y=s.read(q,a,active=(0,),threshold=t,limit=None)
            self.assertEqual(records(x),records(y))
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaises(ValueError):code_from64(np.full(64,1e300),lay)
        with self.assertRaises(ValueError):role_bounds(p.blocks[0],np.full(lay.roles[0],np.finfo(np.float32).max,dtype=np.float32))
        with self.assertRaises(ValueError):role_bounds(p.blocks[0],np.full(lay.roles[0],np.nan,dtype=np.float32))

    def test_budget_forged_and_stale_preparation(self):
        b,_=make_bank(n=12);c=b.pages[0].code;a=activation(b,c)
        cap=12*(b.layout.roles[0]*8+4)
        s=PreparedRoleSession(b,max_prepared_bytes=cap);p=s.prepare_role(0,c,a)
        self.assertIs(s.prepare_role(0,c,a),p);self.assertEqual(p.logical_bytes,cap)
        with self.assertRaises(MemoryError):s.prepare_role(1,c,a)
        with self.assertRaises(ValueError):s.read_screened(replace(p),c,a)
        foreign=PreparedRoleSession(b,max_prepared_bytes=cap)
        with self.assertRaises(ValueError):foreign.read_screened(p,c,a)
        del p;gc.collect();self.assertEqual(s.prepared_bytes,0)
        p=s.prepare_role(1,c,a);self.assertEqual(s.prepared_bytes,cap)
        z=a.zones[0];self.assertTrue(b.learn(a,Event(c.fingerprint,100,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.prepare_role(1,c,a)
        with self.assertRaises(ValueError):s.read_screened(p,c,a)

    def test_prepare_never_reads_dormant_zones(self):
        b,_=make_bank(n=32);c=b.pages[0].code;full=activation(b,c);limited=activation(b,c,1)
        s=PreparedRoleSession(b,max_prepared_bytes=20000);screen=s.prepare_role(0,c,limited)
        self.assertEqual(set(screen.zones),set(limited.zones))
        n=sum(p.zone in screen.zones for p in b.pages)
        self.assertEqual(screen.build_source_bytes,n*b.layout.roles[0]*4)
        self.assertEqual(screen.logical_bytes,n*(b.layout.roles[0]*8+4))
        with self.assertRaises(ValueError):s.prepare_role(0,c,limited,zones=(999,))
        with self.assertRaises(ValueError):s.read_screened(screen,c,full)
        r=s.read_screened(screen,c,full,zones=screen.zones,threshold=-1,limit=2)
        d=s.read(c,full,active=(0,),zones=screen.zones,threshold=-1,limit=2)
        self.assertEqual(records(r.receipt),records(d));self.assertIs(s.qualify_result(r.receipt),r.receipt)

    def test_staged_screen_receipt_qualifies_and_merges(self):
        b,_=make_bank(n=32);c=b.pages[2].code;a=activation(b,c);s=PreparedRoleSession(b,max_prepared_bytes=10000)
        p=s.prepare_role(1,c,a);x=s.read_screened(p,c,a,zones=a.zones[:2],threshold=-1,limit=2)
        y=s.read_screened(p,c,a,zones=a.zones[2:],threshold=-1,limit=2)
        z=s.merge_zones(x.receipt,y.receipt);d=s.read(c,a,active=(1,),threshold=-1,limit=2)
        self.assertTrue(z.certified_global_topk);self.assertEqual(records(z),records(d));self.assertIs(s.qualify_result(z),z)
        a0=b.plan(c,[0.]*b.zones,[0.]*b.zones,[.5]*4,1)
        empty=s.read_screened(p,c,a0);self.assertFalse(empty.receipt.hits);self.assertEqual(empty.stats.matrix_bytes_read,0)

if __name__=='__main__':unittest.main()
