import unittest,dataclasses
from collections import Counter
import numpy as np
from crossed_panel import *
from typed_credit_basis import TypedCreditBasis

class TestCrossedPanel(unittest.TestCase):
    def test_inventory_and_foldover(self):
        self.assertEqual(len(star()),24)
        self.assertEqual(len(extra_held()),8)
        self.assertFalse(set(star())&set(extra_held()))
        for phase in 'AB':
            rows=inventory(phase)
            self.assertEqual(len(rows),160)
            self.assertEqual(Counter(s.split for s in rows),{'fit':48,'cal':48,'heldout':64})
            for k,sub in [(k,[s for s in rows if s.split==k])for k in SPLIT_GROUPS]:
                self.assertEqual(len({s.group for s in sub}),2)
                for i in range(len(AXES)):self.assertEqual(sum(s.bits[i]for s in sub)*2,len(sub))
    def test_exact_axis_isolation(self):
        for phase in 'AB':
            for group in range(6):
                for base in ((0,)*7,(1,)*7):
                    a=source(group,base,phase)
                    av={f.name:f.value(a.raw)for f in factors(a.raw)}
                    for i,k in enumerate(AXES):
                        b=source(group,tuple(1-v if j==i else v for j,v in enumerate(base)),phase)
                        bv={f.name:f.value(b.raw)for f in factors(b.raw)}
                        self.assertEqual([x for x in av if av[x]!=bv[x]],[k],(a,b,k))
    def test_identity_homonyms_and_aliases(self):
        a,b=source(0,(0,)*7),source(1,(0,)*7)
        x,y=observations(a),observations(b)
        self.assertEqual(x[0].b[-1].label,y[0].b[-1].label)
        self.assertNotEqual(x[0].validate(),y[0].validate())
        alias=source(0,(0,0,0,0,0,0,1))
        z=observations(alias)
        self.assertEqual(x[0].validate(),z[0].validate())
        self.assertNotEqual(x[0].b[-1].label,z[0].b[-1].label)
        self.assertEqual(required_response(a.raw),required_response(alias.raw))
        # Same display text within one sentence is distinguishable by literal refs, not names.
        raw=a.raw.replace(b'Oscar ref R01',b'Clara ref R01')
        f=parse(raw);self.assertIsNotNone(f)
        self.assertEqual(f.participants[0].name.text(raw),f.participants[1].name.text(raw))
        self.assertNotEqual(f.participants[0].identity.text(raw),f.participants[1].identity.text(raw))
        self.assertIsNone(parse(raw.replace(b'R01',b'R00')))
    def test_parser_refusals(self):
        raw=source(0,(0,)*7).raw
        for bad in (raw+b' extra',raw.replace(b'mass 3',b'mass 99'),raw.replace(b'Dawn',b'Maybe'),raw.replace(b'Who sent',b'Who invented')):
            self.assertIsNone(parse(bad))
            with self.assertRaises(ValueError):factors(bad)
    def test_query_not_selected(self):
        a=source(0,(0,)*7);b=source(0,(0,0,0,1,0,0,0))
        oa,ob=observations(a),observations(b)
        for x,y in zip(oa,ob):
            self.assertEqual(x.validate(),y.validate())
            self.assertEqual(x.role.text(a.raw),y.role.text(b.raw))
            self.assertNotEqual(x.context[-1].text(a.raw),y.context[-1].text(b.raw))
        self.assertNotEqual(required_response(a.raw),required_response(b.raw))
    def test_metadata_not_factor_authority(self):
        a=source(0,(0,)*7)
        b=dataclasses.replace(a,group=5,bits=(1,)*7)
        self.assertEqual(factors(a.raw),factors(b.raw))
        self.assertEqual(observations(a),observations(b))
    def test_crossing_coverage(self):
        c=certificate(inventory())
        self.assertEqual(c['held_novel_combinations'],8)
        self.assertEqual(c['held_novel_rows'],16)
        for split in SPLIT_GROUPS:
            for k,p in c['splits'][split]['pair_coverage'].items():
                self.assertGreaterEqual(p['disjoint_pairs'],2)
                self.assertGreaterEqual(p['independent_groups'],2)
    def test_relation_key_and_paraphrase_holdout(self):
        for phase in 'AB':
            a=source(0,(0,)*7,phase)
            av=relation_key(a.raw)
            for i,k in enumerate(AXES):
                b=source(0,tuple(int(i==j)for j in range(7)),phase)
                self.assertEqual(av==relation_key(b.raw), k in ('template','query','alias'))
            known=[s for s in inventory(phase)if s.split in ('fit','cal')]
            hold=relation_eval(phase)
            self.assertEqual({k:len(v)for k,v in hold.items()},{'known_relation_new_source':16,'novel_relation_combination':16})
            for s in hold['known_relation_new_source']:
                self.assertTrue(any(relation_key(t.raw)==relation_key(s.raw)and t.template!=s.template and t.source_id!=s.source_id for t in known))
            for s in hold['novel_relation_combination']:
                self.assertFalse(any(relation_key(t.raw)==relation_key(s.raw)for t in known))
            self.assertIsNone(relation_key(b'unknown'))
    def test_read_only_pilot(self):
        for phase in 'AB':
            c=certificate(pilot_inventory(phase))
            self.assertEqual(c['rows'],72)
            for s in c['splits'].values():
                self.assertEqual(len(set(s['teacher_balance'].values())),1)
                for k,v in s['pair_coverage'].items():
                    self.assertGreaterEqual(v['disjoint_pairs'],2)
                    self.assertEqual(v['independent_groups'],2)
    def test_composition_source_exclusion(self):
        rows=composition_inventory()
        self.assertEqual(len(rows),32)
        self.assertFalse({s.raw for s in rows}&{s.raw for s in inventory()})
        self.assertTrue(all(s.split=='composition'for s in rows))
        with self.assertRaises(ValueError):read_witness(rows[0],np.ones(8,np.float32),True,'synthetic-not-native')
    def test_v3_pairing_exact_source_certificate(self):
        # Synthetic all-constant read: structural coverage must match, qualification must abstain.
        m=TypedCreditBasis(seed=11)
        rows=inventory()
        for src in rows:
            if src.split=='heldout':continue
            w=NativeReadWitness.from_array(src.source_id,0,src.raw,0,src.split,factors(src.raw),'identity_set',np.ones(16,np.float32),True)
            m.observe(w)
        result=m.fit();c=certificate(rows)
        for k,r in result['factors'].items():
            for split in ('fit','cal'):
                self.assertEqual(r[split]['disjoint_pairs'],c['splits'][split]['pair_coverage'][k]['disjoint_pairs'])
            self.assertFalse(r['qualified'])
    def test_teacher_badge_absent_and_balance(self):
        for phase in 'AB':
            c=certificate(inventory(phase))
            for split in SPLIT_GROUPS:
                counts=c['splits'][split]['teacher_balance'].values()
                self.assertEqual(len(set(counts)),1)
            if phase=='B':
                for s in inventory(phase):self.assertNotIn(required_response(s.raw).encode(),s.raw)
if __name__=='__main__':unittest.main()
