import unittest,dataclasses,numpy as np
from .codec import Policy,Memory,Page,GeometryCache,dictionary,canonical,key as tkey,refs,lattice_pack,lattice_unpack,INTERNAL_TOL,capture
from .gate import SharedGate,verify
from .world import make,operations
from .adversarial import fixture,update,audit
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import values,_probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..hkb.lattice import Field

class Tests(unittest.TestCase):
    def get(self,seed=23801,mode='geo',lattice=False,regime='repeated',n=24):
        b,f,p,r=make(seed,n,regime);g=SharedGate(b,Policy(('sense',),seed,mode,True,lattice_bits=40 if lattice else 0),1<<30);return g,f,p,r
    def test_wire_actual(self):
        for mode in ('geo','flat'):
            g,f,p,r=self.get(mode=mode);m=g.issued.memory;self.assertEqual(m.allocation()['total'],len(m.wire()));self.assertTrue(m.content_current())
            a=audit(g,[key(w,p[w])for w in f]);self.assertEqual(a['positive'],len(f))
    def test_lattice_integer_round_trip(self):
        x=np.array([0.,2**-40,-2**-40,.02, -.03]);q=lattice_pack(x,1.,40);y=lattice_unpack(q,len(x),1.,40);self.assertLessEqual(np.max(abs(x-y)),2**-40)
        self.assertIsNone(lattice_unpack(q+b'x',len(x),1.,40))
    def test_lattice_canonical_stable(self):
        p=Policy(('sense',),1,'geo',True,lattice_bits=40);x=canonical((.123456789,.543210987,.333332224),p)
        self.assertEqual(x,canonical(x,p));self.assertEqual(sum(x),1.)
        g,f,places,r=self.get(mode='geo',lattice=True);m=g.issued.memory
        for page in m.pages:
            z=page.decode(m.policy,m.templates,g.cache)
            for k,field in z.items():
                source=factual(g.owner,_probe(k)).paired;self.assertEqual(field.rows,tuple((i,l,canonical(q,m.policy))for i,l,q in source.rows))
    def test_source_only_epoch(self):
        g,f,p,r=self.get(mode='flat');old=g.issued
        w=list(f)[0];x=update(g,(Write(write_packet('spare','red',f[w],p[w]),None),));self.assertEqual(x['old_generation'],x['generation']);self.assertEqual(x['old_source'],x['source']);self.assertFalse(old.current())
    def test_last_anchor_rebases(self):
        for mode in ('flat','geo'):
            b,f,p,r=fixture(23803);g=SharedGate(b,Policy(('sense',),23803,mode,True),1<<30);ids=list(f);rare=tkey((.75,.15,.10));self.assertIn(rare,{tkey(q)for _,q in g.issued.memory.templates})
            for i in (0,8,16):
                w=ids[i];v=Field(tuple((j,l,(.13,.37,.5))if j==0 else(j,l,q)for j,l,q in f[w].rows));x=update(g,tuple(Write(write_packet(w,z,v,p[w],1),0)for z in ('red','blue')))
            self.assertNotIn(rare,{tkey(q)for _,q in g.issued.memory.templates});self.assertGreaterEqual(x['metrics']['rebased'],2);self.assertEqual(audit(g,[key(w,p[w])for w in f])['positive'],len(f))
    def test_omitted_slot_refusal(self):
        g,f,p,r=self.get(mode='flat');old=g.issued;d=g.commit(g.prepare(old,operations(f,p,r,'repeated')[0][1]));m,stats=g.build_candidate(d)
        # construct candidate with one page omitted; dictionary may have
        # orphaned anchors; either M envelope or full source gate rejects.
        with self.assertRaises(ValueError):
            z=Memory.assemble(m.owner,m.policy,m.epoch,m.templates,m.pages[:-1]);g.issue((z,stats),d)
        self.assertIs(g.pending,d);self.assertFalse(old.current())
    def test_template_tamper_refusal(self):
        g,f,p,r=self.get(mode='flat');old=g.issued;d=g.commit(g.prepare(old,operations(f,p,r,'repeated')[0][1]));m,stats=g.build_candidate(d);i,v=m.templates[0];bad=tuple((j,tuple(reversed(q))if j==i else q)for j,q in m.templates)
        with self.assertRaises(ValueError):
            z=Memory.assemble(m.owner,m.policy,m.epoch,bad,m.pages);g.issue((z,stats),d)
        self.assertIs(g.pending,d);self.assertFalse(old.current())
    def test_payload_tamper_refusal(self):
        g,f,p,r=self.get(mode='geo');m=g.issued.memory;p=m.pages[0];bad=dataclasses.replace(p,payload=p.payload+b'x');self.assertFalse(bad.valid(m.policy,m.templates));self.assertIsNone(bad.decode(m.policy,m.templates,g.cache))
    def test_one_grid_mutation_refusal(self):
        g,f,p,r=self.get(mode='flat',lattice=True);old=g.issued
        d=g.commit(g.prepare(old,operations(f,p,r,'repeated')[0][1]));m,stats=g.build_candidate(d)
        page=m.pages[0];fields=page.decode(m.policy,m.templates,g.cache);k=next(iter(fields));rows=list(fields[k].rows);i,l,q=rows[0];eps=2**-40
        rows[0]=(i,l,(q[0]+eps,q[1],q[2]-eps));fields[k]=Field(tuple(rows))
        changed=capture(page.slots,fields,m.policy,m.templates,g.cache);self.assertIsNotNone(changed)
        z=Memory.assemble(m.owner,m.policy,m.epoch,m.templates,(changed,*m.pages[1:]))
        with self.assertRaises(ValueError):g.issue((z,stats),d)
        self.assertIs(g.pending,d);self.assertFalse(old.current())
    def test_cap_immutable_refusal(self):
        g,f,p,r=self.get(mode='flat');g.combined_budget=g.allocation()['combined'];old=g.issued;d=g.commit(g.prepare(old,operations(f,p,r,'repeated')[0][1]));c=g.build_candidate(d)
        with self.assertRaises(ValueError):g.issue(c,d,budget=g.combined_budget+10000)
        with self.assertRaises(ValueError):g.issue(c,d)
        self.assertIs(g.pending,d);self.assertFalse(old.current());self.assertEqual(old.read_batch((next(iter(old.memory._index)),))[0][0],'stale_or_pending')
    def test_lattice_local_recoding(self):
        g,f,p,r=self.get(mode='geo',lattice=True);old=g.issued;ops=operations(f,p,r,'repeated')[:2]
        for _,op in ops:update(g,op)
        self.assertFalse(old.current());self.assertLessEqual(audit(g,[key(w,p[w])for w in f])['max_error'],INTERNAL_TOL)
        for page in g.issued.memory.pages:
            z=page.decode(g.policy,g.issued.memory.templates,g.cache)
            for k,field in z.items():
                source=factual(g.owner,_probe(k)).paired;self.assertEqual(field.rows,tuple((i,l,canonical(q,g.policy))for i,l,q in source.rows))
if __name__=='__main__':unittest.main()
