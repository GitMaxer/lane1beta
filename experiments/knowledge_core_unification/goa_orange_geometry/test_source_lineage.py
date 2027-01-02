import unittest
from .source_lineage import LineageOwner,LineageHandle


class LineageTests(unittest.TestCase):
    def test_exact_unicode_and_prefix_lookup(self):
        e=[f'source/participant/{i:04d}/event/alpha' for i in range(240)]+['é','e\u0301','源/关系/🟠','source/zero\x00tail','Lineage','lineage']
        groups=[f'group:{i//4}' for i in range(len(e))]
        owner=LineageOwner('HKB-X');owner,h=owner.append_and_consume(owner.empty_handle(),e,groups)
        self.assertEqual(h.evidence_count,len(e));self.assertEqual(h.group_count,len(set(groups)))
        for s in e:
            index=owner.evidence_index(s);self.assertIsNotNone(index);self.assertEqual(owner.evidence_at(index),s);self.assertTrue(owner.seen_evidence(h,s))
        for s in set(groups):self.assertEqual(owner.group_at(owner.group_index(s)),s);self.assertTrue(owner.seen_group(h,s))
        for s in ('source/participant/0000/event/alph','source/participant/0240/event/alpha','É','source/zero','LINEAGE'):
            self.assertIsNone(owner.evidence_index(s));self.assertFalse(owner.seen_evidence(h,s))
        actual,actualg=owner.materialize(h);self.assertEqual(set(actual),set(e));self.assertEqual(set(actualg),set(groups))

    def test_append_prefix_stable_and_shared_handles(self):
        base=LineageOwner('HKB-1');base,h=base.append_and_consume(base.empty_handle(),['id:b','id:c'],['g:b','g:c'])
        index=base.evidence_index('id:b');old_digest=base.digest
        newer,h2=base.append_and_consume(h,['id:a','id:d'],['g:a','g:d'])
        self.assertEqual(newer.evidence_index('id:b'),index)
        self.assertEqual(base.digest,old_digest);self.assertEqual(newer.generation,base.generation+1)
        newer.validate(h);self.assertTrue(newer.seen_evidence(h,'id:b'));self.assertFalse(newer.seen_evidence(h,'id:a'))
        self.assertTrue(newer.seen_evidence(h2,'id:a'))
        other=newer.consume(newer.empty_handle(),['id:a','id:b'],['g:a','g:b'])
        self.assertFalse(newer.seen_evidence(other,'id:c'));self.assertTrue(newer.seen_evidence(h2,'id:c'))
        self.assertEqual(set(newer.materialize(h)[0]),{'id:b','id:c'})
        self.assertEqual(set(newer.materialize(other)[0]),{'id:a','id:b'})

    def test_shared_multi_handle_update_atomic_and_exact(self):
        a=LineageOwner('shared');h1=a.empty_handle();h2=a.empty_handle()
        b,hs=a.append_and_consume_many((h1,h2),['e1','e2'],['g1','g1'])
        self.assertIs(hs[0],hs[1]);other,h=b.append_and_consume(b.empty_handle(),['e3'],['g2'])
        shared,updated=other.append_and_consume_many((hs[0],h),['e4'],['g3'])
        sequential,x=other.append_and_consume(hs[0],['e4'],['g3']);y=sequential.consume(h,['e4'],['g3'])
        self.assertEqual(shared.digest,sequential.digest);self.assertEqual(updated,(x,y))
        before=shared.digest
        fresh=shared.empty_handle()
        with self.assertRaisesRegex(ValueError,'source group already consumed'):shared.append_and_consume_many((fresh,updated[0]),['new-id'],['g1'])
        self.assertEqual(shared.digest,before);self.assertIsNone(shared.evidence_index('new-id'))

    def test_exact_replay_groups_atomic_refusal(self):
        owner=LineageOwner('HKB-2');owner,h=owner.append_and_consume(owner.empty_handle(),['id1','id2'],['same-source','same-source'])
        self.assertEqual(h.group_count,1);before=(owner.digest,owner.generation,owner.evidence_count)
        with self.assertRaisesRegex(ValueError,'source group already consumed'):owner.append_and_consume(h,['new-id'],['same-source'])
        with self.assertRaisesRegex(ValueError,'evidence ID already consumed'):owner.append_and_consume(h,['id1'],['new-group'])
        with self.assertRaisesRegex(ValueError,'duplicate evidence'):owner.append_and_consume(h,['x','x'],['g','g'])
        self.assertEqual((owner.digest,owner.generation,owner.evidence_count),before)
        self.assertIsNone(owner.evidence_index('new-id'))
        with self.assertRaises(ValueError):owner.consume(h,['missing'],['missing-group'])

    def test_colliding_caller_hashes_not_false_duplicate(self):
        # Both supplied group objects have the same Python hash; exact UTF-8
        # canonicalization and byte comparison must distinguish them.
        class Colliding(str):
            def __hash__(self):return 7
        owner=LineageOwner('source');owner,h=owner.append_and_consume(owner.empty_handle(),[Colliding('e1')],[Colliding('alpha')])
        owner,h=owner.append_and_consume(h,[Colliding('e2')],[Colliding('beta')])
        self.assertEqual(h.group_count,2);self.assertTrue(owner.seen_group(h,'alpha'));self.assertTrue(owner.seen_group(h,'beta'))
        with self.assertRaisesRegex(ValueError,'source group already consumed'):owner.append_and_consume(h,['e3'],[Colliding('alpha')])
        self.assertFalse(owner.seen_group(h,Colliding('gamma')))

    def test_different_owner_prefix_and_invalid_handle_refused(self):
        original=LineageOwner('source');original,h=original.append_and_consume(original.empty_handle(),['e1'],['g1'])
        wrong=LineageOwner('source');wrong,other=wrong.append_and_consume(wrong.empty_handle(),['other'],['g-other'])
        with self.assertRaises(ValueError):wrong.validate(h)
        with self.assertRaises(ValueError):LineageOwner('different').validate(h)
        forged=LineageHandle(h.source_version,h.generation,h.prefix_digest,b'\x80',h.group_bits)
        with self.assertRaises(ValueError):original.validate(forged)
        # Same exact prefix built independently can validate the original handle.
        same=LineageOwner('source');same,h2=same.append_and_consume(same.empty_handle(),['e1'],['g1'])
        self.assertEqual(same.digest,original.digest);same.validate(h)

    def test_bulk_update_and_lookup_exact(self):
        e=[f'campaign:subject:{i//16:04d}:window:{i%16:02d}' for i in range(1800)];g=[f'participant:{i//16:04d}' for i in range(1800)]
        owner=LineageOwner('source');owner,h=owner.append_and_consume(owner.empty_handle(),e,g)
        query=e[::7]+['absent:'+x for x in e[::9]];found=owner._evidence.lookup_many(query)
        self.assertEqual(set(found),set(e[::7]));self.assertEqual(set(owner.materialize(h)[0]),set(e))
        # Reordering batch input cannot alter exact dictionary encoding/digest.
        a=LineageOwner('source');a,ha=a.append_and_consume(a.empty_handle(),list(reversed(e)),list(reversed(g)))
        self.assertEqual(a.digest,owner.digest);self.assertEqual(ha.evidence_bits,h.evidence_bits);self.assertEqual(ha.group_bits,h.group_bits)

if __name__=='__main__':unittest.main()
