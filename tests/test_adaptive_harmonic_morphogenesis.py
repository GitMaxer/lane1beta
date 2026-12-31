"""HMT-2 contracts: geometry, prospective retention, chemistry and replay."""
from dataclasses import replace
import importlib.util
import unittest

import numpy as np

from ziwago.core import harmonic_microzones as h
from ziwago.core import adaptive_harmonic_morphogenesis as a


def random_bins(rng,n):
    x=rng.integers(0,256,(n,8,5),dtype=np.int16)
    while True:
        s=np.sort(x,axis=-1)
        bad=np.any(s[...,1:]==s[...,:-1],axis=-1)
        if not bad.any():
            return s
        x[bad]=rng.integers(0,256,(int(bad.sum()),5),dtype=np.int16)


def source_panel(rng,name,n,kind="alias"):
    if kind=="alias":
        anchor=np.empty((n,8,5),int); near=anchor.copy(); far=anchor.copy()
        for i in range(n):
            for m in range(8):
                orbit=(int(rng.integers(0,256))+np.arange(4)*64)%256
                rival=(orbit+(16,32,48)[m%3])%256
                excluded=set(orbit)|set(rival)
                s=next(int(t) for t in rng.permutation(256)
                       if t not in excluded and (t+1)%256 not in excluded)
                anchor[i,m]=[*orbit,s]
                near[i,m]=[*orbit,(s+1)%256]
                far[i,m]=[*rival,s]
    else:
        anchor=random_bins(rng,n)
        far=random_bins(rng,n)
        near=anchor.copy()
        if kind=="random":
            for i in range(n):
                for m in range(8):
                    near[i,m,0]=next(int(t) for t in rng.permutation(256)
                                      if t not in anchor[i,m])
    # Randomly interchange source left/right, ranking must come from overlap.
    swap=rng.random((n,8))<.5
    left=np.where(swap[...,None],far,near)
    right=np.where(swap[...,None],near,far)
    return a.ContrastBatch(tuple(f"{name}-{i}" for i in range(n)),"synthetic-owner",(0,)*n,
                           anchor,left,right,np.ones((n,8),bool))


def chemistry(tick=0, time_ms=0., **kw):
    d=dict(tick=tick,time_ms=time_ms,zone_ids=tuple(range(8)),
           atp=(1.,)*8,ado=(0.,)*8,ach=1.,ne=1.,da=1.,ht=.3,f_mod=1.,awake=True,owner_id="synthetic-owner")
    return a.ResonanceChemistry(**(d|kw))


def role_law(rng,shifts):
    x=random_bins(rng,8)
    def pair(name,z):
        return h.PairBatch(tuple(f"{name}{i}" for i in range(len(z))),
                           z,h.shift_bins(z,shifts),np.ones(z.shape[:2],bool))
    return a.qualify_role_transport(a.RolePairEvidence("synthetic-owner",(0,)*4,pair("fit",x[:4])),
                                    a.RolePairEvidence("synthetic-owner",(0,)*4,pair("val",x[4:])))


class HMT2Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.fixed=a.HarmonicGeometry.fixed()
        self.fit=source_panel(self.rng,"fit",16)
        self.val=source_panel(self.rng,"val",16)
        self.protected=source_panel(self.rng,"old",16,"protected")
        self.policy=a.MorphPolicy(max_swaps=2)

    def proposal(self,c=None,**kw):
        return a.propose_morphogenesis(self.fixed,self.fit,self.val,self.protected,
                                       c or chemistry(),policy=self.policy,**kw)

    def test_fixed_geometry_parity_and_mixed_equivariance(self):
        b=random_bins(self.rng,10)
        np.testing.assert_array_equal(self.fixed.encode(b),h.encode(b))
        g=self.fixed.replace(0,1,8).replace(3,3,4)
        self.assertNotEqual(g.identity,self.fixed.identity)
        self.assertEqual(g.frequencies[0][0],1)
        x=g.encode(b)
        for k in range(256):
            s=(np.arange(8)*13+k)%256
            np.testing.assert_allclose(g.rotate(x,s),g.encode(h.shift_bins(b,s)),
                                       rtol=0,atol=6e-16)
        s=np.zeros(8,int);s[3]=37
        unchanged=[0,1,2,4,5,6,7]
        self.assertEqual(g.rotate(x,s)[:,unchanged].tobytes(),x[:,unchanged].tobytes())
        with self.assertRaises(ValueError):
            g.replace(0,0,9)
        with self.assertRaises(ValueError):
            g.replace(0,2,128)

    def test_morphogenesis_fit_held_protected_and_budget(self):
        p=self.proposal()
        self.assertEqual(len(p.selected),2)
        self.assertEqual(len(p.evidence_sha256),64)
        self.assertTrue(any(e.status=="budget_rejected" for e in p.evidence))
        for m,e in enumerate(p.evidence):
            self.assertEqual(p.candidate.frequencies[m][0],1)
            if m in p.selected:
                self.assertEqual((e.fit_before,e.fit_after),(0,16))
                self.assertEqual((e.validation_before,e.validation_after),(0,16))
                self.assertEqual(e.protected_before,e.protected_after)
                self.assertEqual(sum(f!=g for f,g in zip(self.fixed.frequencies[m],p.candidate.frequencies[m])),1)
            else:
                self.assertEqual(self.fixed.frequencies[m],p.candidate.frequencies[m])
        self.assertEqual(p,self.proposal())

    def test_validation_retention_and_source_ties(self):
        # Validation all already correct, so no honest held rank gain.
        p=a.propose_morphogenesis(self.fixed,self.fit,
              source_panel(self.rng,"otherheld",16,"protected"),self.protected,
              chemistry(),policy=self.policy)
        self.assertFalse(p.selected)
        self.assertTrue(all(e.status=="validation_rejected" for e in p.evidence))
        # Construct a retention negative control: HMT-1's discarded
        # high-frequency plane has strong signal in a different SDR world.
        # Ratio 1 requires strictly preserving old correct margins.
        p=a.propose_morphogenesis(self.fixed,self.fit,self.val,self.protected,chemistry(),
                                 policy=a.MorphPolicy(max_swaps=8,protected_margin_ratio=1.))
        self.assertTrue(any(e.status=="retention_rejected" for e in p.evidence))
        tied=replace(self.fit,right=self.fit.left.copy())
        p=a.propose_morphogenesis(self.fixed,tied,self.val,self.protected,chemistry(),policy=self.policy)
        self.assertFalse(p.selected)
        self.assertTrue(all(e.status=="insufficient_contrasts" and e.ties>=16 for e in p.evidence))

    def test_chemistry_gate_and_chronology(self):
        for c in (chemistry(f_mod=0.),chemistry(awake=False),chemistry(atp=(0.,)*8),
                  chemistry(ado=(1.,)*8)):
            p=self.proposal(c)
            self.assertFalse(p.selected)
            self.assertTrue(all(e.status=="chemistry_closed" for e in p.evidence))
        c=chemistry(atp=(0.,)+(1.,)*7)
        p=self.proposal(c)
        self.assertEqual(p.evidence[0].status,"chemistry_closed")
        self.assertNotIn(0,p.selected)
        with self.assertRaises(ValueError):
            a.propose_morphogenesis(self.fixed,self.fit,self.fit,self.protected,chemistry())
        with self.assertRaises(ValueError):
            a.propose_morphogenesis(self.fixed,replace(self.fit,owner_id="other"),self.val,self.protected,chemistry())
        with self.assertRaises(ValueError):
            a.propose_morphogenesis(self.fixed,replace(self.fit,source_ticks=(1,)*16),
                                    self.val,self.protected,chemistry())

    def test_resonance_chemical_interventions_and_locality(self):
        b=random_bins(self.rng,2)
        s=a.initial_resonance(self.fixed,chemistry())
        status=np.full(8,a.ACTIVE)
        s,_=a.advance_resonance(s,a.ResonanceEvent("first",1,1.,status,b[0],"synthetic-owner"),chemistry())
        event=a.ResonanceEvent("next",2,4.,status,b[1],"synthetic-owner")
        c=chemistry(1,1.)
        base,receipt=a.advance_resonance(s,event,c)
        for key,value in (("ach",.2),("ne",.2),("da",.2),("ht",1.3)):
            alt,rec=a.advance_resonance(s,event,replace(c,**{key:value}))
            self.assertGreater(np.linalg.norm(base.coordinates-alt.coordinates),1e-6,key)
            self.assertNotEqual(receipt.injection,rec.injection)
        for key,value in (("atp",(.2,)+(1.,)*7),("ado",(.8,)+(0.,)*7)):
            alt,rec=a.advance_resonance(s,event,replace(c,**{key:value}))
            self.assertGreater(np.linalg.norm(base.coordinates[0]-alt.coordinates[0]),1e-6,key)
            self.assertEqual(base.coordinates[1:].tobytes(),alt.coordinates[1:].tobytes())
        asleep,rec=a.advance_resonance(s,event,replace(c,awake=False))
        self.assertEqual(rec.injection,(0.,)*8)
        np.testing.assert_allclose(asleep.coordinates,s.coordinates*np.asarray(rec.decay)[:,None])
        self.assertEqual(s.tick,1)
        self.assertFalse(s.coordinates.flags.writeable)

    def test_missing_silence_clock_and_explicit_transport(self):
        b=random_bins(self.rng,2)
        s=a.initial_resonance(self.fixed,chemistry())
        active=np.full(8,a.ACTIVE)
        s,_=a.advance_resonance(s,a.ResonanceEvent("first",1,1.,active,b[0],"synthetic-owner"),chemistry())
        c=chemistry(1,1.)
        status=np.array([a.SILENT]+[a.MISSING]*6+[a.ACTIVE])
        bins=np.full((8,5),-1);bins[7]=b[1,7]
        event=a.ResonanceEvent("second",2,2.,status,bins,"synthetic-owner")
        nxt,rec=a.advance_resonance(s,event,c)
        self.assertGreater(rec.injection[0],0.)
        self.assertEqual(rec.injection[1:7],(0.,)*6)
        self.assertEqual(rec.alignment[:7],(None,)*7)
        law=role_law(self.rng,np.arange(8)*17)
        with self.assertRaises(ValueError):
            a.advance_resonance(s,event,c,law=law,modules=[0])
        for wrong in (replace(law,owner_id="other"),replace(law,latest_source_tick=2)):
            with self.assertRaises(ValueError):
                a.advance_resonance(s,event,c,law=wrong,modules=[7])
        transformed,rr=a.advance_resonance(s,event,c,law=law,modules=[7])
        self.assertEqual(rr.transport[7],119)
        self.assertEqual(rr.transport_status[7],"applied")
        self.assertEqual(nxt.coordinates[:7].tobytes(),transformed.coordinates[:7].tobytes())
        closed=replace(c,atp=(1.,)*7+(0.,))
        gated,gr=a.advance_resonance(s,event,closed,law=law,modules=[7])
        baseline,_=a.advance_resonance(s,event,closed)
        self.assertEqual(gr.requested_transport[7],119)
        self.assertEqual(gr.transport[7],0)
        self.assertEqual(gr.transport_status[7],"chemistry_closed")
        self.assertEqual(gated.coordinates.tobytes(),baseline.coordinates.tobytes())
        with self.assertRaises(ValueError):
            a.advance_resonance(s,event,chemistry())
        with self.assertRaises(ValueError):
            a.advance_resonance(s,replace(event,tick=3),c)
        with self.assertRaises(ValueError):
            a.advance_resonance(s,replace(event,source_id="first"),c)
        with self.assertRaises(ValueError):
            a.advance_resonance(s,event,replace(c,zone_ids=tuple(reversed(range(8)))))
        with self.assertRaises(ValueError):
            a.advance_resonance(s,event,replace(c,owner_id="other"))
        with self.assertRaises(ValueError):
            a.advance_resonance(s,replace(event,owner_id="other"),c)

    def _trajectory(self,capacity,n=12):
        s=a.initial_resonance(self.fixed,chemistry(),capacity=capacity)
        receipts=[]
        law=role_law(self.rng,np.array([7,21,36,49,65,90,120,255]))
        for i,b in enumerate(random_bins(self.rng,n),1):
            status=np.full(8,a.ACTIVE)
            if i%3==0: status[2]=a.MISSING
            if i%4==0: status[5]=a.SILENT
            event=a.ResonanceEvent(f"event-{i}",i,float(i),status,b,"synthetic-owner")
            c=chemistry(i-1,float(i-1),ach=.2+.1*i,ne=.5+.03*i)
            s,r=a.advance_resonance(s,event,c,law=law,modules=[0,1,3])
            receipts.append((b,r))
            # Convex-mixing of subunit sparse source bounds all per-plane norms.
            self.assertTrue(np.all(np.linalg.norm(s.coordinates.reshape(8,4,2),axis=-1)
                                   <=a.PAIR_NORM_BOUND+1e-12))
        return s,receipts

    @staticmethod
    def _oracle(geometry,records):
        x=np.zeros((8,8))
        for bins,r in records:
            source=geometry.encode(bins)
            source[np.asarray(r.status)!=a.ACTIVE]=0.
            g=np.asarray(r.injection)
            x=geometry.rotate(x,r.transport)*((1.-g)*np.asarray(r.decay))[:,None]+source*g[:,None]
        return x

    def test_complete_replay_atomic_migration(self):
        state,records=self._trajectory(32)
        proposal=self.proposal(chemistry(state.tick,state.time_ms))
        new,receipt=a.commit_morphogenesis(state,proposal)
        self.assertEqual(len(receipt.changes),2)
        self.assertEqual(new.geometry,proposal.candidate)
        self.assertEqual(state.tail_mass,(0.,)*8)
        exact=self._oracle(new.geometry,records)
        np.testing.assert_allclose(new.coordinates,exact,atol=1e-15,rtol=0)
        changed={(e.module,e.plane) for e in receipt.changes}
        for m in range(8):
            for k in range(4):
                if (m,k) not in changed:
                    self.assertEqual(new.coordinates[m,2*k:2*k+2].tobytes(),
                                     state.coordinates[m,2*k:2*k+2].tobytes())
        with self.assertRaises(ValueError):
            a.commit_morphogenesis(new,proposal)
        with self.assertRaises(ValueError):
            a.commit_morphogenesis(state,replace(proposal,chemistry=chemistry()))
        np.testing.assert_array_equal(state.coordinates,self._oracle(self.fixed,records))

    def test_sequential_morphogenesis_budget_and_replay(self):
        state,records=self._trajectory(32)
        first=self.proposal(chemistry(state.tick,state.time_ms))
        new,r=a.commit_morphogenesis(state,first)
        f=source_panel(self.rng,"fit2",16)
        v=source_panel(self.rng,"val2",16)
        p=source_panel(self.rng,"old2",16,"protected")
        c=chemistry(new.tick,new.time_ms)
        second=a.propose_morphogenesis(new.geometry,f,v,p,c,policy=self.policy)
        self.assertTrue(second.selected)
        self.assertFalse(set(first.selected)&set(second.selected))
        with self.assertRaises(ValueError):
            a.commit_morphogenesis(new,second)
        b=random_bins(self.rng,1)[0]
        event=a.ResonanceEvent("next-event",new.tick+1,new.time_ms+1.,
                               np.full(8,a.ACTIVE),b,"synthetic-owner")
        advanced,rr=a.advance_resonance(new,event,c)
        records.append((b,rr))
        second=a.propose_morphogenesis(advanced.geometry,f,v,p,
                                       chemistry(advanced.tick,advanced.time_ms),policy=self.policy)
        final,receipt=a.commit_morphogenesis(advanced,second)
        self.assertEqual(receipt.owner_id,"synthetic-owner")
        self.assertEqual(receipt.evidence_sha256,second.evidence_sha256)
        self.assertEqual(final.last_morph_tick,advanced.tick)
        np.testing.assert_allclose(final.coordinates,self._oracle(final.geometry,records),rtol=0,atol=1e-15)
        self.assertEqual(sum(f!=g for old,new in zip(state.geometry.frequencies,final.geometry.frequencies)
                             for f,g in zip(old,new)),len(first.selected)+len(second.selected))

    def test_tail_bound_and_rollback(self):
        state,records=self._trajectory(2)
        proposal=self.proposal(chemistry(state.tick,state.time_ms))
        old=state.coordinates.tobytes()
        with self.assertRaises(a.MigrationRefused):
            a.commit_morphogenesis(state,proposal)
        self.assertEqual(old,state.coordinates.tobytes())
        self.assertEqual(len(state.terms),2)
        new,receipt=a.commit_morphogenesis(state,proposal,max_omitted_error=a.PAIR_NORM_BOUND)
        exact=self._oracle(new.geometry,records)
        for r in receipt.changes:
            err=np.linalg.norm(new.coordinates[r.module,2*r.plane:2*r.plane+2]-
                               exact[r.module,2*r.plane:2*r.plane+2])
            self.assertLessEqual(err,r.omitted_l2_bound+1e-14)
            self.assertGreater(r.omitted_l2_bound,0.)
            self.assertEqual(new.pair_error_bound[r.module,r.plane],r.omitted_l2_bound)
        # A long measured silent/missing interval reduces the forgotten tail.
        status=np.full(8,a.MISSING)
        successor,r=a.advance_resonance(new,a.ResonanceEvent("missing",new.tick+1,new.time_ms+500.,
                             status,np.full((8,5),-1),"synthetic-owner"),chemistry(new.tick,new.time_ms))
        self.assertTrue(np.all(successor.pair_error_bound<=new.pair_error_bound))
        self.assertGreater(len(receipt.changes),0)

    def test_native_snapshot_bridge_mock_and_stale(self):
        class Owner:
            n_zones=16
            tick=13
            time_ms=31.
            zone_atp=np.linspace(0,1,16)
            zone_ado=np.linspace(1,0,16)
            def bundle(self):
                return dict(tick=self.tick,time_ms=self.time_ms,ach=.2,ne=.3,da=.4,ht=.5,f_mod=.6,awake=True)
        owner=Owner()
        ids=(0,2,4,6,8,10,12,15)
        c=a.capture_native_chemistry(owner,ids,owner_id="native-fixture")
        self.assertEqual(c.zone_ids,ids)
        self.assertEqual(c.atp,tuple(owner.zone_atp[list(ids)]))
        self.assertEqual(c.ado,tuple(owner.zone_ado[list(ids)]))
        with self.assertRaises(ValueError):
            a.capture_native_chemistry(owner,(0,)*7,owner_id="native-fixture")
        with self.assertRaises(ValueError):
            a.capture_native_chemistry(owner,(16,)*8,owner_id="native-fixture")
        class Stale(Owner):
            def bundle(self):
                b=super().bundle()
                self.tick+=1
                return b
        with self.assertRaises(ValueError):
            a.capture_native_chemistry(Stale(),ids,owner_id="native-fixture")

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch not installed")
    def test_native_actual_physio_capture(self):
        from ziwago.organism.physiology import OrganismPhysiology
        owner=OrganismPhysiology(16)
        before=owner.telemetry()
        c=a.capture_native_chemistry(owner,(0,2,4,6,8,10,12,14),owner_id="native-fixture")
        self.assertEqual(before,owner.telemetry())
        self.assertEqual(c.tick,before["tick"])
        self.assertEqual(c.ach,before["ach"])

    def test_bad_input_and_noop_proposal(self):
        with self.assertRaises(ValueError):
            chemistry(atp=(float("nan"),)*8)
        with self.assertRaises(ValueError):
            chemistry(ado=(1.1,)*8)
        s=a.initial_resonance(self.fixed,chemistry())
        no=self.proposal(chemistry(f_mod=0.))
        n,r=a.commit_morphogenesis(s,no)
        self.assertIs(n,s)
        self.assertEqual(r.changes,())
        with self.assertRaises(ValueError):
            a.commit_morphogenesis(s,self.proposal(),max_omitted_error=-1.)


if __name__=="__main__":
    unittest.main()
