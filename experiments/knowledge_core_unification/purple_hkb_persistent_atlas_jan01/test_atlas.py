import unittest
from dataclasses import replace
from unittest.mock import patch
from ...hmce.typed_atlas.typed_atlas import Anchor
from ..hkb.bound_world import world,report,record
from ..hkb.body import _receipt,_id
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_complete_issuance_jan01.complete import CompleteSeal,_source_inventory
from ..purple_hkb_key_audit_jan01.issuance import Gate as StockGate
from ..purple_hkb_compact_issuance_jan01.directory import seal
from .atlas import PersistentAtlas,bootstrap
from .persistent import PMap,WitnessBucket
from .issuance import Gate,Write,Revoke

class Tests(unittest.TestCase):
    def setUp(self):
        self.w=world(271401,24,reserved=("single",));self.o=self.w.body;self.old=self.o._atlas
        self.a=PersistentAtlas.attach(self.o)
        self.g=Gate(HybridMemory.acquire(self.o,("sense",),width=256,seed=271401),self.o)
    def op(self):
        return Write(report("obs-held-1","red","held-1",self.w.states["held-2"],revision=1),0)
    def issue(self,ops):
        d=self.g.commit(self.g.prepare(self.g.issued,ops));out=self.g.issue(self.g.issued.memory.refresh(),d)
        self.assertTrue(out.current());self.assertEqual(self.a._state.seal,bootstrap(self.o).seal)
        return out
    def snapshot(self):
        o=self.o;a=self.a
        return (a._state,a._last_delta,self.g.issued,tuple(o._journal),dict(o._active),
                {k:(v,dict(v))for k,v in o._postings.items()},{k:(v,set(v))for k,v in o._members.items()},
                dict(o._counts),dict(self.g.incidence.sources))
    def rollback(self,s):
        state,last,prior,journal,active,post,members,counts,incidence=s;o=self.o
        self.assertIs(self.a._state,state);self.assertIs(self.a._last_delta,last);self.assertIs(self.g.issued,prior)
        self.assertTrue(prior.current());self.assertEqual(tuple(o._journal),journal)
        self.assertEqual(dict(o._active),active);self.assertTrue(all(o._active[k] is v for k,v in active.items()))
        self.assertEqual(set(o._postings),set(post));self.assertEqual(set(o._members),set(members));self.assertEqual(dict(o._counts),counts)
        for k,(v,rows) in post.items():self.assertIs(o._postings[k],v);self.assertEqual(dict(v),rows)
        for k,(v,rows) in members.items():self.assertIs(o._members[k],v);self.assertEqual(set(v),rows)
        self.assertTrue(all(self.g.incidence.sources[k] is v for k,v in incidence.items()))
    def test_exact_attach_pin_entry_evidence_identities_and_retire_old(self):
        a=self.a;old=self.old
        self.assertFalse(old._active)
        for sid,entry in old._sources.items():
            self.assertIs(a._sources[sid],entry);self.assertTrue(a.current(self.o._owner,entry.pin))
        for key,rows in old._index.items():
            self.assertTrue(all(x is y for x,y in zip(rows,a._index[key])))
        self.assertTrue(all(x is y for x,y in zip(old._history,a._history)))
        with self.assertRaises(ValueError):old.current(self.o._owner,next(iter(a._sources.values())).pin)
    def test_tree_bulk_and_foreign_anchor_key(self):
        pairs=[(str(i),e)for i,e in enumerate(self.a._history)]
        a=PMap.bulk(pairs);b=PMap()
        for k,v in reversed(pairs):b,_=b.set(k,v)
        self.assertEqual(a.seal,b.seal)
        key=next(k for k in self.a._index if k[0]=="identity")
        anchor=key[1];foreign=Anchor(anchor.namespace,anchor.opaque_id,anchor.digest)
        self.assertNotIn(("identity",foreign),self.a._index)
        with self.assertRaises(ValueError):self.a._index.set(("identity",foreign),self.a._index[key])
    def test_live_old_pin_and_history_identity_after_update(self):
        p=self.o._active["obs-held-1.red"][0];entry=self.a._sources[p.source_id];state=self.a._state
        self.issue([self.op()])
        self.assertFalse(self.a.current(self.o._owner,p))
        self.assertTrue(any(x is entry for x in self.a._history))
        self.assertIs(state.sources[p.source_id],entry)
        with self.assertRaises(ValueError):self.a.revoke(self.o._owner,p)
        foreign=world(271401,24).body
        with self.assertRaises(ValueError):self.a.revoke(foreign._owner,foreign._active[p.source_id][0])
        with self.assertRaises(ValueError):self.a.revoke(self.o._owner,foreign._active[p.source_id][0])
    def test_replay_exact_state_and_delta_identity(self):
        out=self.issue([self.op()]);state=self.a._state;delta=self.a._last_delta
        new=self.issue([replace(self.op(),expected_prior=1)])
        self.assertIs(self.a._state,state);self.assertIs(self.a._last_delta,delta)
        self.assertEqual(out.generation,new.generation);self.assertEqual(new.metrics["writes"],0)
    def test_epoch_changes_but_m_source_root_unchanged(self):
        old=self.g.issued;state=self.a._state
        new=self.issue([Write(report("single-insufficient","red","single",self.w.states["held-0"]),None)])
        self.assertEqual(seal(old.root),seal(new.root));self.assertNotEqual(state.seal,self.a._state.seal)
        self.assertEqual(self.a.epoch,state.epoch+1);self.assertFalse(old.current())
        self.assertEqual([(p.signal,p.slots)for p in old.pages],[(p.signal,p.slots)for p in new.pages])
    def test_same_cardinality_hidden_event_replacement(self):
        s=self.snapshot();real=PersistentAtlas._stage
        def wrong(a,prior,old,new):
            index,refs,keys,nodes=real(a,prior,old,new)
            victim=("event",_id("lab","obs-held-5"));other=("event",_id("lab","obs-held-6"))
            index,c=index.set(victim,index[other]);return index,refs,keys,nodes+c
        with patch.object(PersistentAtlas,"_stage",wrong):
            with self.assertRaisesRegex(ValueError,"persistent root mismatch"):
                self.g.commit(self.g.prepare(self.g.issued,[self.op()]))
        self.rollback(s)
    def test_equal_content_unrelated_bucket_replacement(self):
        s=self.snapshot();real=PersistentAtlas._stage
        def wrong(a,prior,old,new):
            index,refs,keys,nodes=real(a,prior,old,new)
            k=("event",_id("lab","obs-held-5"));b=WitnessBucket.make(index[k].refs())
            assert b.seal==index[k].seal and b is not index[k]
            index,c=index.set(k,b);return index,refs,keys,nodes+c
        with patch.object(PersistentAtlas,"_stage",wrong):
            with self.assertRaisesRegex(ValueError,"unregistered Atlas witness bucket replacement"):
                self.g.commit(self.g.prepare(self.g.issued,[self.op()]))
        self.rollback(s)
    def test_forged_delta_token_keys(self):
        s=self.snapshot();real=PersistentAtlas._publish
        def wrong(a,*args):
            real(a,*args);a._last_delta=replace(a._last_delta,keys=())
        with patch.object(PersistentAtlas,"_publish",wrong):
            with self.assertRaisesRegex(ValueError,"forged Atlas changed-key receipt"):
                self.g.commit(self.g.prepare(self.g.issued,[self.op()]))
        self.rollback(s)
    def test_equal_content_source_entry_replacement(self):
        from ...hmce.typed_atlas.typed_atlas import Entry
        state=self.snapshot();real=PersistentAtlas._publish
        def wrong(a,prior,new,op,sid,old,entry,keys,nodes):
            victim="obs-held-5.red";e=new.sources[victim]
            changed,c=new.sources.set(victim,Entry(e.pin,e.record))
            assert changed.seal==new.sources.seal
            real(a,prior,replace(new,sources=changed),op,sid,old,entry,keys,nodes+c)
        with patch.object(PersistentAtlas,"_publish",wrong):
            with self.assertRaisesRegex(ValueError,"changed exact persistent Entry identity"):
                self.g.commit(self.g.prepare(self.g.issued,[self.op()]))
        self.rollback(state)
    def test_equal_content_history_entry_replacement(self):
        from ...hmce.typed_atlas.typed_atlas import Entry
        from .persistent import History
        state=self.snapshot();real=PersistentAtlas._publish
        def wrong(a,prior,new,op,sid,old,entry,keys,nodes):
            e=new.history[0];changed,c=new.history.mapping.set(0,Entry(e.pin,e.record))
            assert changed.seal==new.history.seal
            real(a,prior,replace(new,history=History(changed)),op,sid,old,entry,keys,nodes+c)
        with patch.object(PersistentAtlas,"_publish",wrong):
            with self.assertRaisesRegex(ValueError,"changed exact persistent Entry identity"):
                self.g.commit(self.g.prepare(self.g.issued,[self.op()]))
        self.rollback(state)
    def test_large_small_witness_bucket_transition(self):
        key=("edge","sense","patient",self.o._anchors["sensor"])
        self.assertIsNotNone(self.a._index[key].large)
        names=[f"held-{i}"for i in range(18)]
        ops=[Revoke(_receipt(self.o._active["obs-"+s+"."+grp][0]))for s in names for grp in ("red","blue")]
        self.issue(ops)
        self.assertIsNotNone(self.a._index[key].small)
        ops=[Write(report("obs-"+s,grp,s,self.w.states[s],revision=1),0)for s in names for grp in ("red","blue")]
        self.issue(ops);self.assertIsNotNone(self.a._index[key].large)
    def test_direct_unmanaged_actual_source_registration_poisoned(self):
        row=self.o._active["obs-held-1.red"][1];from ..hkb.contract import Observation,encode,decode
        changed=Observation.parse(self.op().packet,self.o.parameters)
        raw=encode(decode(self.op().packet));source=self.o._source(changed,raw)
        self.a.register(self.o._owner,source,expected_prior=0)
        self.assertFalse(self.g.issued.current())
    def test_source_head_allocation_cap_and_reacquire(self):
        w=world(271407,12,reserved=("single",));w.body._atlas._limits=replace(w.body._atlas._limits,sources=24)
        a=PersistentAtlas.attach(w.body);g=Gate(HybridMemory.acquire(w.body,("sense",),seed=271407),w.body)
        orig=g.issued;state=a._state
        op=Write(report("new","red","single",w.states["held-0"]),None)
        with self.assertRaisesRegex(ValueError,"new source must begin at revision0"):
            g.commit(g.prepare(orig,[op]))
        self.assertIs(a._state,state);self.assertTrue(orig.current())
        sid="obs-held-1.red";d=g.commit(g.prepare(orig,[Revoke(_receipt(w.body._active[sid][0]))]))
        out=g.issue(orig.memory.refresh(),d)
        with self.assertRaises(ValueError):g.commit(g.prepare(out,[op]))
        d=g.commit(g.prepare(out,[Write(report("obs-held-1","red","held-1",w.states["held-1"],revision=1),0)]))
        self.assertTrue(g.issue(out.memory.refresh(),d).current())
    def test_partial_wide_rollback_exact_state(self):
        s=self.snapshot();ops=[Write(report("obs-held-"+str(i),grp,"held-"+str(i),self.w.states["held-0"],revision=1),0)
                             for i in range(1,20)for grp in ("red","blue")]
        ops[-1]=replace(ops[-1],expected_prior=99)
        with self.assertRaises(ValueError):self.g.commit(self.g.prepare(self.g.issued,ops))
        self.rollback(s);self.issue([self.op()])
    def test_outside_state_replacement_same_root_refused(self):
        state=self.a._state;self.a._state=replace(state)
        self.assertEqual(self.a._state.seal,state.seal);self.assertFalse(self.g.issued.current())
    def test_attach_rejects_missing_or_equal_cardinality_index(self):
        w=world(271403,12);a=w.body._atlas
        a._index[("event",_id("lab","obs-held-5"))]=a._index[("event",_id("lab","obs-held-6"))]
        with self.assertRaises(ValueError):PersistentAtlas.attach(w.body)
        self.assertIs(w.body._atlas,a);self.assertTrue(a._active)
    def test_attach_rejects_hidden_history(self):
        w=world(271405,12);a=w.body._atlas
        a._history=a._history[:-1]
        with self.assertRaises(ValueError):PersistentAtlas.attach(w.body)
        self.assertIs(w.body._atlas,a)
    def test_shared_head_and_bucket_metadata_exact(self):
        w=world(271401,24,reserved=("single",));a=PersistentAtlas.attach(w.body,share_metadata=True)
        self.assertIs(a._state.sources,a._state.heads)
        g=Gate(HybridMemory.acquire(w.body,("sense",),width=256,seed=271401),w.body)
        op=self.op();d=g.commit(g.prepare(g.issued,[op]));out=g.issue(g.issued.memory.refresh(),d)
        self.assertIs(a._state.sources,a._state.heads)
        k=("event",_id("lab","obs-held-1"));edge=("edge","sense","agent",w.body._anchors["held-1"])
        self.assertIs(a._index[k],a._index[edge])
        self.assertEqual(a._state.seal,bootstrap(w.body).seal)
        p=_receipt(w.body._active["obs-held-1.red"][0]);d=g.commit(g.prepare(out,[Revoke(p)]));out=g.issue(out.memory.refresh(),d)
        self.assertIsNot(a._state.sources,a._state.heads)
        d=g.commit(g.prepare(out,[Write(report("obs-held-1","red","held-1",w.states["held-2"],revision=2),1)]));out=g.issue(out.memory.refresh(),d)
        self.assertIs(a._state.sources,a._state.heads);self.assertEqual(a._state.seal,bootstrap(w.body).seal)
    def test_current_stock_parity(self):
        v=world(271401,24,reserved=("single",));g=StockGate(HybridMemory.acquire(v.body,("sense",),width=256,seed=271401),v.body)
        self.assertEqual(bootstrap(v.body).seal,self.a._state.seal)
        for op in [self.op(),Write(report("obs-held-1","blue","held-1",self.w.states["held-2"],revision=1),0),
                   Write(report("obs-held-1","green","held-1",self.w.states["held-3"],place=("lab","south",7)),None)]:
            d=g.commit(g.prepare(g.issued,[op]));out=g.issue(g.issued.memory.refresh(),d)
            actual=self.issue([op]);self.assertEqual(seal(actual.root),seal(out.root));self.assertEqual(actual.generation,out.generation)
            control=bootstrap(v.body);current=self.a._state
        for name in ("sources","heads","index","history","orders"):self.assertEqual(getattr(control,name).seal,getattr(current,name).seal)
        self.assertEqual(v.body._postings,self.o._postings);self.assertEqual(v.body._counts,self.o._counts);self.assertEqual(v.body._members,self.o._members)
        for key,bucket in v.body._atlas._index.items():
            # Stock independent pin objects differ by owner; canonical root
            # and ordered receipt metadata remain exact.
            # Anchor keys use the corresponding actual owner anchor.
            own=tuple(self.o._anchors[x.opaque_id] if type(x)is Anchor else x for x in key)
            self.assertEqual([_receipt(w.pin) for w in bucket],[_receipt(w.pin) for w in self.a._index[own]])

if __name__=="__main__":unittest.main()
