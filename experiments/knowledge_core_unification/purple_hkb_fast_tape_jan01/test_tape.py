import unittest
from dataclasses import replace
from unittest.mock import patch
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt,_id
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,FEATURES,collect,request
from ..purple_hkb_deep_law_jan01.law import HistoryIndex
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from .fixture import ops,duplicate,LEAK_IDS,revision
from .gate import TapeGate,Write,Revoke
from .tape import Tape
from .law import train,predict,rebind

class SourceTests(unittest.TestCase):
    def setUp(self):
        self.w=World(273401);self.samples=[self.w.fit[0],self.w.fit[1],self.w.cal[0]]
        self.o=KnowledgeBody("small-tape",[i for s in self.samples for i in s.ids]+list(LEAK_IDS),SCHEMA)
        self.w.install(self.o,self.samples[:2],(0,1,2),"fit");self.w.install(self.o,self.samples[2:],(0,1,2),"cal")
        self.a=PersistentAtlas.attach(self.o);self.g=TapeGate(self.o);self.t=self.g.tape
    def exact(self):
        self.assertTrue(self.t.current());self.assertTrue(self.t.exact(Tape(self.o)))
        data,p,m=collect(self.o);self.assertEqual(p,self.t.global_proof());self.assertEqual(m["chains"],len(self.t.chains))
        for f in FEATURES:
            arr,_=self.t.arrays(f)
            for part in ("fit","validate"):
                self.assertTrue(np.array_equal(arr[part][0],data[f][part][0]));self.assertTrue(np.array_equal(arr[part][1],data[f][part][1]))
    def snapshot(self):
        return (self.a._state,self.a._last_delta,self.t.roots,self.t.versions,self.t.token,
                dict(self.t.events),dict(self.t.chains),dict(self.o._active),tuple(self.o._journal))
    def rollback(self,s):
        state,delta,roots,versions,token,events,chains,active,journal=s
        self.assertIs(self.a._state,state);self.assertIs(self.a._last_delta,delta)
        self.assertIs(self.t.roots,roots);self.assertIs(self.t.versions,versions);self.assertIs(self.t.token,token)
        self.assertEqual(dict(self.t.events),events);self.assertEqual(dict(self.t.chains),chains)
        self.assertTrue(all(self.t.events[k] is v for k,v in events.items()))
        self.assertTrue(all(self.t.chains[k] is v for k,v in chains.items()))
        self.assertEqual(dict(self.o._active),active);self.assertEqual(tuple(self.o._journal),journal)
        self.exact()
    def test_exact_cold_sample_proofs_and_actual_refs(self):
        self.exact()
        for stamp in self.t.events.values():
            self.assertTrue(any(self.o._active[p.source_id][1] is stamp.row for p in stamp.pins))
            self.assertTrue(all(self.o._active[p.source_id][0] is p for p in stamp.pins))
    def test_actual_revocation_local_closure(self):
        s=self.samples[0];sid=s.tag+"-event-2.fit-red";old=self.t.roots_for(8)
        m=self.g.transact([Revoke(_receipt(self.o._active[sid][0]))])
        self.assertEqual(m["tape_affected_targets"],1);self.assertEqual(len(self.t.chains),2)
        self.assertNotEqual(self.t.roots_for(8),old);self.exact()
    def test_stale_partial_cas_rolls_actual_and_tape_state(self):
        s=self.samples[0];snapshot=self.snapshot();op=revision(s,1,0,.2)
        with self.assertRaises(ValueError):self.g.transact([op[0],replace(op[1],expected_prior=99)])
        self.rollback(snapshot)
    def test_duplicate_cell_cross_partition_rollback(self):
        s=duplicate(self.w);snapshot=self.snapshot()
        with self.assertRaisesRegex(ValueError,"duplicate context cell"):self.g.transact(ops([s]))
        self.rollback(snapshot)
    def test_leaked_group_overlap_rolls_back(self):
        s=self.samples[2];snapshot=self.snapshot()
        packets=[Write(paired("orphan-validate","fit-"+grp,"validate",s.ids[0],s.target_pred,s.ids[3],s.states[0],s.states[3],
                              place=("lab",s.context,999)),None)for grp in ("red","blue")]
        with self.assertRaisesRegex(ValueError,"fit/cal entity or group overlap"):self.g.transact(packets)
        self.rollback(snapshot)
    def test_competing_prefix_local_closure_and_recovery(self):
        s=self.samples[0];oldroots=self.t.roots_for(8);pred=f"prep-{(s.cell[3]+1)%4}"
        packets=[Write(paired("competitor","fit-"+grp,"fit",s.ids[0],pred,s.ids[2],s.states[0],s.states[2],
                              place=("lab",s.context,s.time-1)),None)for grp in ("red","blue")]
        m=self.g.transact(packets);self.assertEqual(m["tape_affected_targets"],1);self.assertEqual(len(self.t.chains),2);self.exact()
        m=self.g.transact([Revoke(_receipt(self.o._active["competitor.fit-"+grp][0]))for grp in ("red","blue")])
        self.assertEqual(len(self.t.chains),3);self.assertEqual(self.t.roots_for(8)[:2],oldroots[:2])
        self.assertGreater(self.t.roots_for(8)[2],oldroots[2]);self.exact()
    def test_same_route_competitor_disqualifies_unchanged_target_event(self):
        s=self.samples[0];oldroots=self.t.roots_for(8)
        packets=[Write(paired("same-route-competitor","fit-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                              place=("lab",s.context,s.time)),None)for grp in ("red","blue")]
        m=self.g.transact(packets)
        self.assertEqual(m["tape_direct_events"],1);self.assertGreaterEqual(m["tape_requalified_events"],2)
        self.assertEqual(len(self.t.chains),2);self.exact()
        self.g.transact([Revoke(_receipt(self.o._active["same-route-competitor.fit-"+grp][0]))for grp in ("red","blue")])
        self.assertEqual(len(self.t.chains),3);self.assertEqual(self.t.roots_for(8)[:2],oldroots[:2]);self.exact()
    def test_reverse_route_competitor_disqualifies_unchanged_prefix(self):
        s=self.samples[0]
        packets=[Write(paired("reverse-route-competitor","fit-"+grp,"fit",s.ids[0],s.middle_pred,s.ids[2],s.states[0],s.states[2],
                              place=("lab",s.context,s.time-1)),None)for grp in ("red","blue")]
        m=self.g.transact(packets)
        self.assertEqual(m["tape_direct_events"],1);self.assertGreaterEqual(m["tape_requalified_events"],2)
        self.assertEqual(len(self.t.chains),2);self.exact()
        self.g.transact([Revoke(_receipt(self.o._active["reverse-route-competitor.fit-"+grp][0]))for grp in ("red","blue")])
        self.assertEqual(len(self.t.chains),3);self.exact()
    def test_move_target_context_then_restore(self):
        s=self.samples[0];old=self.t.roots_for(8)
        m=self.g.transact(revision(s,1,0,.4,restore=True,place=("lab","ctx-"+str((s.cell[1]+1)%4),s.time)))
        self.assertEqual(m["tape_affected_targets"],1);self.assertEqual(len(self.t.chains),2);self.exact()
        self.g.transact(revision(s,2,1,.4,restore=True))
        self.assertEqual(len(self.t.chains),3);self.assertEqual(self.t.roots_for(8)[0],old[0])
        self.assertNotEqual(self.t.roots_for(8)[1],old[1]);self.exact()
    def test_replay_preserves_roots_versions(self):
        old=self.t.roots;versions=self.t.versions;op=ops([self.samples[0]])[0]
        m=self.g.transact([replace(op,expected_prior=0)])
        self.assertEqual(m["writes"],0);self.assertTrue(all(a is b for a,b in zip(old,self.t.roots)));self.assertEqual(self.t.versions,versions);self.exact()
    def test_hidden_unrelated_equal_content_atlas_replacement(self):
        from ..purple_hkb_persistent_atlas_jan01.persistent import WitnessBucket
        s=self.samples[0];snapshot=self.snapshot();real=PersistentAtlas._stage
        victim=("event",_id("lab",self.samples[1].tag+"-event-2"))
        def wrong(a,prior,old,new):
            index,refs,keys,nodes=real(a,prior,old,new)
            b=WitnessBucket.make(index[victim].refs());index,c=index.set(victim,b);return index,refs,keys,nodes+c
        with patch.object(PersistentAtlas,"_stage",wrong):
            with self.assertRaisesRegex(ValueError,"unregistered Atlas witness bucket replacement"):
                self.g.transact(revision(s,1,0,.2))
        self.rollback(snapshot)

class CapabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .fixture import fresh
        cls.w=fresh(273403);PersistentAtlas.attach(cls.w.calibration);cls.g=TapeGate(cls.w.calibration)
        _,_,chosen,_t,_c=train(cls.g.tape,cls.w.seed,features=(17,))
        cls.law=chosen[17]
    def test_rehashed_feature_version_admission_refused(self):
        from hashlib import sha256
        l=self.law;fake=replace(l,version=l.version+1);fake=replace(fake,digest=sha256(fake.packed()).hexdigest())
        self.assertFalse(fake.intact());self.assertFalse(fake.current())
        with self.assertRaises(ValueError):rebind(fake)
    def test_unrelated_source_acquisition_preserves_exact_law_object(self):
        s=self.w.fit[0];l=self.law;prior=self.g.tape.roots_for(17);epoch=self.w.calibration._atlas.epoch
        ops2=[Write(paired("unrelated-orphan","fit-"+grp,"fit",s.ids[0],s.target_pred,s.ids[3],s.states[0],s.states[3],
                           place=("lab",s.context,997)),None)for grp in ("red","blue")]
        m=self.g.transact(ops2)
        self.assertGreater(self.w.calibration._atlas.epoch,epoch);self.assertEqual(self.g.tape.roots_for(17),prior)
        self.assertTrue(l.current());self.assertIs(rebind(l),l)
        mem=HybridMemory.acquire(self.w.prefix,tuple(SCHEMA),width=256,seed=self.w.seed)
        r=predict(mem,request(self.w.held[0]),17,l,HistoryIndex.issue(self.w.prefix))
        self.assertEqual(r.status,"hypothesis");self.assertFalse(r.execution_permitted)

if __name__=="__main__":unittest.main()
