import copy,dataclasses,unittest
import numpy as np
from lifecycle_v8 import *
Q=np.random.default_rng(42).normal(size=64).astype(np.float32)
def model(*,cfg=None):
    m=LifecycleV8(cfg or Config(enabled=True,max_slots=6,max_active_coefficients=35,max_total_coefficients=56))
    for w in (0,1):m.append_window(law_sources(w,{'Dawn':'direct','Night':'reverse'}),w)
    return m
class TestV8(unittest.TestCase):
    def test_two_windows_and_sparse_axis(self):
        m=LifecycleV8(Config(enabled=True))
        m.append_window(law_sources(0,{'Dawn':'direct','Night':'reverse'}),0)
        self.assertEqual(len(m.slots),0);self.assertEqual(len(m.active),0)
        m.append_window(law_sources(1,{'Dawn':'direct','Night':'reverse'}),1)
        self.assertEqual(len(m.active),4);self.assertTrue(all(k[1]=='kind'for k in m.active))
        self.assertEqual(m.summary()['active_coefficients'],14)
    def test_order_and_old_exact(self):
        for order,offset in [(DIRECTIONS,100),(DIRECTIONS[::-1],200)]:
            m=LifecycleV8(Config(enabled=True))
            for w in (0,1):m.append_window(law_sources(w,{'Dawn':'direct','Night':'reverse'},offset=offset),w,directions=(order[0],))
            old={k:c.digest for k,c in m.active.items()};anchors=dict(m.anchors);slots=dict(m.slots)
            for w in (2,3):m.append_window(law_sources(w,{'Dawn':'direct','Night':'reverse'},offset=offset),w,directions=(order[1],))
            self.assertEqual(len(m.active),4)
            self.assertEqual({k:m.active[k].digest for k in old},old)
            self.assertEqual({k:m.anchors[k]for k in anchors},anchors);self.assertEqual(m.slots,slots)
    def test_new_context_and_slots_preserve_exact(self):
        m=model();old={k:c.digest for k,c in m.active.items()};anchors=dict(m.anchors);slots=dict(m.slots)
        for w in (2,3):m.append_window(law_sources(w,{'Dusk':'reverse','Anchor':'direct'},masses=(1,3,7,9)),w,routes=('Dusk',))
        self.assertEqual(m.summary()['active_coefficients'],21);self.assertEqual({k:m.active[k].digest for k in old},old)
        for w in (4,5):m.append_window(law_sources(w,{'Mist':'direct','Storm':'reverse'},labels=('stone','cloth')),w)
        self.assertEqual(m.summary()['active_coefficients'],35);self.assertEqual(len(m.slots),6)
        self.assertEqual({k:m.slots[k]for k in slots},slots);self.assertEqual({k:m.anchors[k]for k in anchors},anchors)
        self.assertEqual({k:m.active[k].digest for k in old},old)
    def test_new_same_context_schema_never_reindex(self):
        m=model();old={k:c.digest for k,c in m.active.items()};slots=dict(m.slots)
        for w in (2,3):m.append_window(law_sources(w,{'Dawn':'reverse','Night':'direct'},labels=('stone','cloth')),w)
        self.assertEqual(len(m.active),8);self.assertEqual({k:m.active[k].digest for k in old},old)
        self.assertTrue(all(m.slots[k]==v for k,v in slots.items()))
        raw=make_source((0,2),'Dawn',((2,'metal','smooth'),(8,'stone','rough'))).raw
        r=m.sidecar(raw,Q).payload
        for p in r['participants']:
            label=dict(p['labels_observed'])['kind']
            target={m.slots[('kind',k)]for k in(('metal','wood')if label=='metal'else('cloth','stone'))}
            self.assertTrue(all(set(x['slots'])==target for x in p['maps']if x['axis']=='kind'and x['status']=='qualified_sidecar_prediction'))
    def test_parameter_and_slot_capacity_no_eviction(self):
        m=model(cfg=Config(enabled=True,max_slots=4,max_active_coefficients=14,max_total_coefficients=28))
        old={k:c.digest for k,c in m.active.items()}
        for w in (2,3):m.append_window(law_sources(w,{'Dusk':'reverse','Anchor':'direct'}),w,routes=('Dusk',))
        self.assertEqual({k:c.digest for k,c in m.active.items()},old)
        self.assertTrue(any(x['event']=='parameter_capacity_refused'for x in m.events))
        for w in (4,5):m.append_window(law_sources(w,{'Mist':'direct','Storm':'reverse'},labels=('stone','cloth')),w)
        self.assertEqual(len(m.slots),4);self.assertEqual({k:c.digest for k,c in m.active.items()},old)
        self.assertTrue(any(x['event']=='unadmitted_slot_refused'for x in m.events))
    def test_revision_requires_two_fresh_evidence_and_preserves_unrelated(self):
        m=model();old={k:c.digest for k,c in m.active.items()}
        m.append_window(law_sources(2,{'Dawn':'reverse','Anchor':'direct'}),2,routes=('Dawn',))
        self.assertEqual({k:c.digest for k,c in m.active.items()},old)
        m.append_window(law_sources(3,{'Dawn':'reverse','Anchor':'direct'}),3,routes=('Dawn',))
        for k,c in m.active.items():
            if k[0]=='Dawn':self.assertEqual(c.version,2);self.assertNotEqual(c.digest,old[k])
            else:self.assertEqual(c.digest,old[k])
        self.assertEqual({c.digest for c,_ in m.archive},{old[k]for k in old if k[0]=='Dawn'})
    def test_failed_replacement_retires_stale_when_budget_full(self):
        m=model(cfg=Config(enabled=True,max_active_coefficients=14,max_total_coefficients=14))
        for w in (2,3):m.append_window(law_sources(w,{'Dawn':'reverse','Anchor':'direct'}),w,routes=('Dawn',))
        self.assertTrue(all(k[0]=='Night'for k in m.active));self.assertEqual(m._allocated(),14)
        self.assertTrue(any(x['event']=='retired_failed_replacement'for x in m.events))
    def test_revoke_restore_and_correction_no_authority(self):
        m=model();old={k:c for k,c in m.active.items()};a=next(iter(old.values()));sid,rev,_=a.support[0];src=m.live[sid][0]
        affected={k for k,c in old.items()if any(s==sid and v==rev for s,v,h in c.support)}
        anchors=dict(m.anchors);m.revoke(sid,rev)
        self.assertEqual(set(m.active),set(old)-affected)
        for k in m.active:self.assertEqual(m.active[k].digest,old[k].digest)
        self.assertEqual({c.digest for c,_ in m.archive},{old[k].digest for k in affected})
        m.restore(sid,rev);self.assertEqual(m.live[sid][0].revision,rev+1);self.assertEqual(m.live[sid][0].raw,src.raw)
        self.assertFalse(m.live[sid][1]);self.assertEqual(set(m.active),set(old)-affected);self.assertEqual(m.anchors,anchors)
        if m.active:
            a=next(iter(m.active.values()));s,v,_=a.support[0];raw=m.live[s][0].raw
            f=parse(raw);sp=f.participants[0].measurement;modified=raw[:sp.start]+b'9'+raw[sp.end:]
            m.correct(s,v,modified);self.assertFalse(any(c.digest==a.digest for c in m.active.values()))
            self.assertEqual(m.anchors,anchors)
    def test_known_ref_append_no_new_vote_and_raw_dedup(self):
        m=model();old={k:c.digest for k,c in m.active.items()}
        src=make_source((0,1),'Dawn',((3,'metal','smooth'),(7,'wood','rough')),split='fit',window=2)
        m.append_window([src],2);self.assertFalse(m.live[src.source_id][1]);self.assertEqual({k:c.digest for k,c in m.active.items()},old)
        prev=m.snapshot()
        with self.assertRaises(ValueError):m.append_window([dataclasses.replace(src,source_id='forged',window=3)],3)
        self.assertTrue(m.verify_snapshot(prev))
    def test_null_law_and_budget_transaction(self):
        m=LifecycleV8(Config(enabled=True))
        for w in (0,1):m.append_window(law_sources(w,{'Null':'null','Anchor':'direct'}),w,routes=('Null',))
        self.assertEqual(len(m.active),0)
        m=LifecycleV8(Config(enabled=True,max_snapshot_bytes=2048));snap=m.snapshot()
        with self.assertRaises(ValueError):m.append_window(law_sources(0,{'Dawn':'direct','Night':'reverse'}),0)
        self.assertTrue(m.verify_snapshot(snap))
    def test_fresh_random_law_and_global_no_unnecessary_local(self):
        for i,seed in enumerate((3907,3911,3923)):
            m=LifecycleV8(Config(enabled=True,seed=seed))
            for w in (0,1):m.append_window(law_sources(w,{'Random':'random','Anchor':'direct'},offset=500+100*i,random_seed=seed),w,routes=('Random',))
            self.assertEqual(len(m.active),0)
        m=LifecycleV8(Config(enabled=True))
        for w in (0,1):m.append_window(law_sources(w,{'Dawn':'direct','Night':'direct'}),w)
        self.assertEqual(len(m.active),0)
    def test_sidecar_no_query_role_selection_or_unknown_authority(self):
        m=model();a=make_source((0,2),'Dawn',((2,'metal','smooth'),(8,'wood','rough')),query=0);b=make_source((0,2),'Dawn',((2,'metal','smooth'),(8,'wood','rough')),query=1)
        x=m.sidecar(a.raw,Q);y=m.sidecar(b.raw,Q);self.assertEqual(x.vector_bytes,Q.tobytes());self.assertEqual(y.vector_bytes,Q.tobytes())
        for p,q in zip(x.payload['participants'],y.payload['participants']):
            self.assertEqual(p['maps'],q['maps']);self.assertEqual(p['anchor_sha'],q['anchor_sha'])
            for z in p['maps']:
                if z['status']=='qualified_sidecar_prediction':
                    norm=abs(p['mass_observed']/10-1)if z['direction']=='B_to_A'else 1.
                    self.assertLessEqual(np.linalg.norm(z['residual']),.25*norm+1e-10)
        u=make_source((0,99),'Dawn',((2,'metal','smooth'),(8,'wood','rough')))
        r=m.sidecar(u.raw,Q);self.assertEqual(r.payload['status'],'unknown_ref_source')
        self.assertTrue(all(z['status'].startswith('abstain')for p in r.payload['participants']for z in p['maps']))
    def test_slots_pending_revocation_and_snapshot(self):
        m=LifecycleV8(Config(enabled=True))
        rows=law_sources(0,{'Dawn':'direct','Night':'reverse'});m.append_window(rows,0)
        for s in rows:
            if s.split=='fit' and observations(s)[0].group==('R000','R001'):m.revoke(s.source_id,0)
        m.append_window(law_sources(1,{'Dawn':'direct','Night':'reverse'}),1)
        self.assertEqual(len(m.slots),0)
        m.append_window(law_sources(2,{'Dawn':'direct','Night':'reverse'}),2);self.assertEqual(len(m.slots),4)
        snap=m.snapshot();bad=copy.deepcopy(snap);bad['slots'][0]['index']=99;self.assertFalse(m.verify_snapshot(bad))
if __name__=='__main__':unittest.main()
