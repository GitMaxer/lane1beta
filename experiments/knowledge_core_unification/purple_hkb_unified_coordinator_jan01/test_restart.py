import unittest,json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import row_at,bytes_table,D
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.hkb.superposition import _probe
from fixture27 import new_target,target_key
from bench29 import reachable_numeric
from restart import capture,prepare
import test_unified

class RestartTests(unittest.TestCase):
    def make(self):
        lw,fw,c,l,ss,qs,cues,reads=test_unified.Tests().make()
        c.write(prefix_ops(ss,'held-prefix'))
        return lw,fw,c,l,ss,qs,cues,reads
    def test_explicit_reissue_current_one_owner(self):
        lw,fw,c,_,ss,qs,cues,reads=self.make()
        f=(cues['old'],);prior=json.loads(c.exchange(reads,f,qs))
        cp=capture(c);p=prepare(cp.raw,expected_sha256=cp.sha256,theta=c.factor.a.theta)
        self.assertEqual(p.body._state(),c.body._state());self.assertEqual(p.body.owner.dumps(),c.body.owner.dumps())
        self.assertEqual(json.loads(p.factual_read(reads[0])),prior['source_reads'][0])
        q=p.admit();fresh=json.loads(q.exchange(reads,f,qs))
        self.assertEqual(fresh['factor_resonances'],prior['factor_resonances'])
        self.assertEqual(fresh['source_reads'],prior['source_reads'])
        a=prior['domain_hypotheses']['results'];b=fresh['domain_hypotheses']['results']
        for x,y in zip(a,b,strict=True):
            self.assertEqual(x['result'],y['result']);self.assertEqual(x['domain_model']['serial']+1,y['domain_model']['serial'])
        self.assertNotEqual(c.body.owner._owner,q.body.owner._owner)
        self.assertEqual(reachable_numeric(q),dict(raw=0,compact=1));self.assertFalse(q.verify(encode(prior),reads,f,qs))
        with self.assertRaises(ValueError):p.admit()
    def test_retired_domain_not_auto_reactivated(self):
        lw,fw,c,_,ss,qs,cues,reads=self.make()
        from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
        from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
        i=c.domains.active()[0];s=next(x for x in lw.fit if slot(x.cell)==i)
        z=c.write(tuple(revision(s,1,0,.2,restore=True)));self.assertEqual(z['domain']['invalidated_domains'],(i,))
        cp=capture(c);q=prepare(cp.raw,expected_sha256=cp.sha256,theta=c.factor.a.theta).admit()
        self.assertEqual(q.domains.active(),c.domains.active());self.assertEqual(q.domains.pending,c.domains.pending)
        self.assertIsNone(q.domains.state.handles[i]);self.assertEqual(q.domains.confirm()['admitted'],(i,))
    def test_pending_recover_no_source_mutate(self):
        lw,fw,c,_,ss,qs,cues,reads=self.make()
        c.body.combined_budget=c.body.allocation()['combined']
        key=fw['future']['combo'];ops=new_target(fw,key);c.write(ops);self.assertIsNone(c.current_source()[1])
        cp=capture(c,pending_operations=ops);p=prepare(cp.raw,expected_sha256=cp.sha256,theta=c.factor.a.theta)
        read=_probe(target_key(fw['tag'],*key)).wire()
        self.assertEqual(json.loads(p.factual_read(read))['body']['factual']['status'],'observed')
        with self.assertRaises(ValueError):p.admit()
        raw=p.body.owner.dumps();p.resume(budget=100000000);q=p.admit()
        self.assertEqual(q.body.owner.dumps(),raw)
        self.assertEqual(q.factor.propose_factor(cues['missing_combo']).status,'candidate_only')
    def test_wrong_digest_source_cut_or_model_proof_refused(self):
        lw,fw,c,_,ss,qs,cues,reads=self.make();cp=capture(c);theta=c.factor.a.theta
        with self.assertRaises(ValueError):prepare(cp.raw,expected_sha256='0'*64,theta=theta)
        with self.assertRaises(ValueError):prepare(cp.raw,expected_sha256=cp.sha256,theta={})
        o=json.loads(cp.raw);table=bytes.fromhex(o['domain']['table']);i=c.domains.active()[0];rows=[row_at(table,j)for j in range(D)];rows[i]=(*rows[i][:-1],bytes(32));o['domain']['table']=bytes_table(rows).hex()
        b=encode(o);p=prepare(b,expected_sha256=sha256(b).hexdigest(),theta=theta)
        with self.assertRaises(ValueError):p.admit()
        p=prepare(cp.raw,expected_sha256=cp.sha256,theta=theta);p.body.write(new_target(fw,fw['future']['combo']))
        with self.assertRaises(ValueError):p.admit()
if __name__=='__main__':unittest.main()
