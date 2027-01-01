"""Unit fixture oracle is a test-only known operator; benchmark learns from real receipts."""
import unittest
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_fast_tape_jan01.law import admit
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,stamps,slot
from ..purple_hkb_active_calibration_jan01.fixture import pool_addresses,author,acquisition
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from .gate import OneOwnerDomains

def fixture(seed=278501):
    w=World(seed);counts=[]
    for i,b in enumerate(DOMAINS):
        f=[s for s in w.fit if b.contains(s.cell)];c=[s for s in w.cal if b.contains(s.cell)]
        if len(f)>=24 and len(c)>=12:counts.append((i,f,c))
    (i,f,c),(j,ff,cc)=counts[:2];fit=f+ff;cal=c+cc
    pool=pool_addresses(w.seed,{s.cell for s in w.fit+w.cal+w.held})
    a=next(a for a in pool['fit']if DOMAINS[i].contains(a.cell))
    extra=author(w,a,DOMAINS[j],'structured')
    o=KnowledgeBody('single-owner-domain-'+str(seed),[k for s in fit+cal+[extra]for k in s.ids],SCHEMA)
    w.install(o,fit,(0,1,2),'fit');w.install(o,cal,(0,1,2),'cal')
    PersistentAtlas.attach(o);b=PersistentCompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),100000000)
    obs=Observer(b);data,groups=obs.tape.arrays(8);fx,fy=data['fit'];cx,cy=data['validate'];base=oracle(w.oracle_matrices);err=np.abs(base.predict(cx)-cy)
    law=admit(obs.tape,8,base,float(err.mean()),float(err.max()),len(fx),len(cx),groups,
              tuple(tuple(map(int,np.unique(fx[:,k])))for k in range(fx.shape[1])))
    return w,obs,OneOwnerDomains(obs,law),i,j,extra,f[0]

def aba_ops(owner,s,event='transient-domain'):
    ops=tuple(Write(paired(event,'fit-'+g,'fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for g in ('red','blue'))
    tmp=KnowledgeBody.loads(owner.dumps())
    for op in ops:tmp.write(op.packet,expected_prior=op.expected_prior)
    return ops+tuple(Revoke(_receipt(tmp._active[event+'.fit-'+g][0]))for g in ('red','blue'))

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.default_seed=278501
    def test_exact_transient_ABA_domain_only(self):
        w,o,d,i,j,e,s=fixture();hi=d.state.handles[i];hj=d.state.handles[j];p=stamps(o.tape);state=o.body._state()
        self.assertTrue(hi.current()and hj.current());r=d.transact(aba_ops(o.owner,s))
        self.assertEqual(stamps(o.tape),p);self.assertEqual(o.body._state()[1:],state[1:]);self.assertEqual(o.body._state()[0],state[0]+4)
        self.assertEqual(r['invalidated_domains'],(i,));self.assertIn(8,r['forced_aba_features']);self.assertFalse(hi.current());self.assertIs(d.state.handles[j],hj);self.assertTrue(hj.current())
        self.assertEqual(d.confirm()['admitted'],(i,));self.assertFalse(hi.current());self.assertTrue(d.state.handles[i].current());self.assertIs(d.state.handles[j],hj)
    def test_actual_acquisition_revision_and_revoke(self):
        w,o,d,i,j,e,s=fixture();hi=d.state.handles[i];hj=d.state.handles[j];old=stamps(o.tape)
        r=d.transact(tuple(acquisition([e])));self.assertEqual(r['invalidated_domains'],(i,));self.assertFalse(hi.current());self.assertTrue(hj.current())
        rv=tuple(Revoke(_receipt(p))for p,row in o.owner._active.values() if row.event.startswith(e.tag+'-event'))
        r=d.transact(rv);self.assertEqual(stamps(o.tape),old);self.assertFalse(hi.current());self.assertTrue(hj.current())
        d.update(DOMAINS[i],w.seed);self.assertTrue(d.state.handles[i].current());self.assertIs(d.state.handles[j],hj)
    def test_geometry_pending_and_explicit_recovery(self):
        w,o,d,i,j,e,s=fixture();hi=d.state.handles[i];hj=d.state.handles[j];o.body.combined_budget=o.body.allocation()['combined']
        r=d.transact(tuple(acquisition([e])));self.assertEqual(r['domain_state'],'geometry_pending');self.assertFalse(hi.current());self.assertFalse(hj.current());self.assertFalse(d.current())
        z=d.resume_geometry(budget=100000000);self.assertTrue(z['domain_current']);self.assertFalse(hi.current());self.assertIs(d.state.handles[j],hj);self.assertTrue(hj.current())
    def test_bypass_and_same_epoch_rebuild_retire(self):
        for bypass in (True,False):
            w,o,d,i,j,e,s=fixture();h=d.state.handles[j];self.assertTrue(h.current())
            if bypass:o.write(tuple(acquisition([e])))
            else:o.rebuild()
            self.assertFalse(d.current());self.assertFalse(h.current())
    def test_optional_tape_failure_source_committed(self):
        w,o,d,i,j,e,s=fixture();before=o.body._state();h=d.state.handles[j]
        # Independently authored conflicting partition completion would
        # duplicate actual context-cell. Use same cell with new event IDs.
        from dataclasses import replace
        from ..purple_hkb_fast_tape_jan01.fixture import ops
        # Same entity across fit and validation is a source-complete tape
        # partition failure, not a failure of authoritative HKB source.
        bad=replace(s,partition='validate',tag='new-partition',time=s.time+400)
        r=d.transact(tuple(ops([bad],group='new-cal')));self.assertEqual(r['domain_state'],'retired_explicit_rebuild')
        self.assertGreater(o.body._state()[0],before[0]);self.assertTrue(o.body.issued.current());self.assertFalse(h.current())
