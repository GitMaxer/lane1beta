"""Known operators only in unit fixtures; benchmark learns each prior from source receipts."""
import unittest,json
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_local_tt_jan01.test_patch import oracle
from ..purple_hkb_transfer_prior_jan01.fixture import variant,authored
from ..purple_hkb_transfer_prior_jan01.prior import local_spec,admit_source,issue as issue_prior,source_data
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_hkb_same_owner_tape_jan01.benchmark import eq
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_mixed_transfer_jan01.fixture import build_mixed,MAPS
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_mixed_transfer_jan01.gate import row_at
from ..purple_hkb_packed_domains_jan01.domains import slot,stamps
from ..purple_hkb_public_interface_jan01.interface import Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate,CodecPolicy
from .authority import AuditedTapeGate,AuditedMixedGate
from .exchange import issue,verify

def audited_clone(g):
    o=KnowledgeBody.loads(g.owner.dumps());PersistentAtlas.attach(o);new=AuditedTapeGate(o);eq(g.tape,new.tape);return new

def to_audited(b):return replace(b,gate=audited_clone(b.gate),guard=audited_clone(b.guard)if b.guard else None)

def known_prior(seed):
    shared=World(seed).oracle_matrices;base=oracle(shared);laws=[];sources=[]
    for n in (0,2,6):
        w=World(seed+n);m=variant(w,shared,'related');fit=[authored(w,s,m,'related','fit')for s in w.fit[:64]];cal=[authored(w,s,m,'related','validate')for s in w.cal[:16]]
        o=KnowledgeBody('audited-prior-unit-'+str(seed+n),[i for s in fit+cal for i in s.ids],SCHEMA)
        w.install(o,fit,(0,1,2),f'w{seed+n}-fit');w.install(o,cal,(0,1,2),f'w{seed+n}-cal');PersistentAtlas.attach(o);g=AuditedTapeGate(o)
        fx,fy,cx,cy,_=source_data(g.tape);spec=base if n==0 else local_spec(base,1,fx,fy)[0];e=np.abs(spec.predict(cx)-cy)
        laws.append(admit_source(g.tape,spec,float(e.mean()),float(e.max())));sources.append((g,fit))
    return shared,issue_prior(base,1,laws),laws,sources

def aba(owner,s,prefix,event):
    ops=tuple(Write(paired(event,prefix+'-'+g,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for g in ('red','blue'))
    tmp=KnowledgeBody.loads(owner.dumps())
    for op in ops:tmp.write(op.packet,expected_prior=op.expected_prior)
    return ops+tuple(Revoke(_receipt(tmp._active[event+'.'+prefix+'-'+g][0]))for g in ('red','blue'))

def query_body(b,samples):
    o=KnowledgeBody(b.w.prefix._owner.namespace,[i for s in samples for i in s.ids],SCHEMA);b.w.install(o,samples,(0,1),f'w{b.w.seed}-held-prefix');return CompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),b.w.seed,representation='flat',locality='direct'),100000000)

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fa,cls.pa,cls.la,cls.sa=known_prior(284101);cls.fb,cls.pb,cls.lb,cls.sb=known_prior(284111)
    def target(self):
        b=to_audited(build_mixed(284121,self.fa,self.fb,MAPS[0]));g=AuditedMixedGate(b.gate,b.guard,make((self.pa,self.pb)));m=g.admit();self.assertEqual(len(m['active']),6)
        samples=[next(s for s in b.w.held if slot(s.cell)==i)for i in range(8)];body=query_body(b,samples)
        return b,g,body,samples,tuple((request(s),8)for s in samples)
    def test_target_and_guard_exact_transient_ABA_domain_only(self):
        for which in ('target','guard'):
            b,g,body,samples,qs=self.target();raw=issue(body,qs,g);actual=b.gate if which=='target'else b.guard
            s=next(s for s in (b.fit if which=='target'else b.guard_samples)if slot(s.cell)in g.active());i=slot(s.cell);prefix=f'w{b.w.seed}-fit'if which=='target'else f'w{b.w.seed}-guard-cal'
            h=g.state.handles[i];others={j:v for j,v in enumerate(g.state.handles)if j!=i and v is not None};proof=stamps(actual.tape)
            affected,r=g.transact(which,aba(actual.owner,s,prefix,'transient-'+which))
            self.assertEqual(stamps(actual.tape),proof);self.assertEqual(affected,[i]);self.assertIn(i,r['transient_domains']);self.assertFalse(h.current());self.assertTrue(all(g.state.handles[j]is v and v.current()for j,v in others.items()))
            self.assertFalse(verify(raw,body,qs,g));z=json.loads(issue(body,qs,g));self.assertEqual(z['results'][i]['status'],'target_domain_unqualified')
            g.admit([i]);self.assertTrue(g.state.handles[i].current());self.assertFalse(h.current())
    def test_prior_same_CAS_retires_dependent_only(self):
        b,g,body,samples,qs=self.target();raw=issue(body,qs,g);a=[i for i in g.active()if row_at(g.state.table,i)[1]==0];other=[i for i in g.active()if i not in a];old=g.state.handles
        src,fit=self.sa[0];s=fit[0];root=src.tape.roots_for(8);r=src.transact(aba(src.owner,s,'w284101-fit','transient-prior-A'))
        self.assertEqual(src.tape.roots_for(8)[:2],root[:2]);self.assertGreater(src.tape.roots_for(8)[2],root[2]);self.assertIn(8,r['forced_aba_features'])
        self.assertFalse(g.state.library.current(0));self.assertTrue(g.state.library.current(1));self.assertFalse(verify(raw,body,qs,g));z=json.loads(issue(body,qs,g))
        self.assertTrue(all(z['results'][i]['status']=='target_domain_unqualified'for i in a));self.assertTrue(all(z['results'][i]['status']=='hypothesis'for i in other))
        g.invalidate_sources();ll=[rebind(l)for l in self.la];new=issue_prior(self.pa.base,self.pa.axis,ll);affected=g.replace_prior(0,new);g.admit(affected)
        self.assertTrue(all(not old[i].current() and g.state.handles[i].current()for i in a));self.assertTrue(all(old[i]is g.state.handles[i]and old[i].current()for i in other))
        type(self).pa=new;type(self).la=ll
    def test_actual_observed_fact_and_tombstone(self):
        b,g,body,samples,qs=self.target();i=next(i for i,v in enumerate(MAPS[0])if v=='random');s=samples[i]
        self.assertEqual(json.loads(issue(body,qs,g))['results'][i]['status'],'target_domain_unqualified')
        event='source-exception'
        ops=tuple(Write(paired(event,'held-extra-'+z,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for z in ('red','blue'))
        body.write(ops);r=json.loads(issue(body,qs,g))['results'][i];self.assertEqual(r['status'],'observed_fact');self.assertIsNone(r['domain_model']);self.assertIsNotNone(r['blue']['ordinal'])
        body.write(tuple(Revoke(_receipt(p))for p,row in body.owner._active.values()if row.event==event))
        r=json.loads(issue(body,qs,g))['results'][i];self.assertEqual(r['status'],'revoked_disputed_or_unknown_exception');self.assertIsNone(r['result']['weights'])
    def test_rollback_and_independent_entity_overlap(self):
        b,g,body,samples,qs=self.target();raw=issue(body,qs,g);old=g.state;source=b.gate;epoch=source.owner._atlas.epoch
        s=b.fit[0];op=Write(paired('rollback-test','w284121-fit-red','fit',s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)
        with self.assertRaises((ValueError,TypeError)):g.transact('target',(op,replace(op,expected_prior=99)))
        self.assertEqual(source.owner._atlas.epoch,epoch);self.assertIs(g.state,old);self.assertTrue(verify(raw,body,qs,g))
        s=next(s for s in b.fit if slot(s.cell)in g.active());o=KnowledgeBody('independent-check-with-overlap',list(s.ids),SCHEMA)
        b.w.install(o,[s],(0,1),'independent-query-group')
        q=CompactGate(o,CodecPolicy(tuple(sorted(SCHEMA)),b.w.seed,representation='flat',locality='direct'),100000000)
        r=json.loads(issue(q,((request(s),8),),g))['results'][0];self.assertEqual(r['status'],'source_group_or_entity_overlap');self.assertIsNone(r['result']['weights'])
    def test_exact_copied_state_does_not_revive(self):
        b,g,body,samples,qs=self.target();raw=issue(body,qs,g);old=g.state;h=next(h for h in old.handles if h is not None)
        g.state=replace(old);self.assertFalse(g.current());self.assertFalse(h.current());self.assertFalse(verify(raw,body,qs,g))
        g.state=old;self.assertFalse(g.current());self.assertFalse(h.current())
        with self.assertRaises(ValueError):g.invalidate_sources()
    def test_transient_with_unrelated_replay_does_not_revoke_other_domain(self):
        b,g,body,samples,qs=self.target();a=next(s for s in b.fit if slot(s.cell)in g.active());i=slot(a.cell)
        other=next(s for s in b.fit if slot(s.cell)in g.active()and slot(s.cell)!=i);j=slot(other.cell);h=g.state.handles[j]
        other_source=other.tag+'-event-2.w284121-fit-red'
        raw=next(v for op,v in reversed(b.gate.owner._journal)if op=='write'and __import__('json').loads(v)['source']==other_source)
        ops=(Write(raw,0),)+aba(b.gate.owner,a,'w284121-fit','transient-with-replay')
        before=b.gate.owner._atlas.epoch;affected,metrics=g.transact('target',ops)
        self.assertEqual(b.gate.owner._atlas.epoch,before+4);self.assertEqual(affected,[i]);self.assertEqual(metrics['writes'],4);self.assertIs(g.state.handles[j],h);self.assertTrue(h.current())
