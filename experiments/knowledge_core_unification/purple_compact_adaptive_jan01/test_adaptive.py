import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ..hkb.bound_world import world,report,HOME
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_compact_walsh_jan01.benchmark import make
from .decoder import CostModel,AdaptiveDecoder,Spec,DenseFactor
from .session import AdaptiveSession

def model():return CostModel.parse(json.loads(Path(__file__).with_name('model.json').read_text()))
class Tests(unittest.TestCase):
    def setUp(self):
        b,states,places,receipts=make(22011,24,'mixed')
        self.states=states;self.places=places;self.receipts=receipts
        self.g=CompactGate(b,CodecPolicy(('sense',),22011,'compact','context',200000,1<<20,128<<10),1000000)
        self.model=model()
        self.keys=tuple((*places[w],'sense','agent',w,'patient')for w in states)
    def test_strict_source_and_proposal_parity(self):
        c=AdaptiveDecoder(self.model,2<<20);s=AdaptiveSession(self.g.issued,c)
        ref=self.g.issued.read_batch(self.keys);out=s.read_batch(self.keys)
        self.assertTrue(all(a[0]==b[0]=='recovered'and _same_field(a[1],b[1])for a,b in zip(ref,out)))
        k=self.keys[0];r=Route(k[:3],k[3],k[4],k[6],ref[0][1])
        a=s.propose((r,),top_k=16);b=self.g.propose((r,),top_k=16);compare_proposals(a,b);self.assertEqual(a.request_sha,b.request_sha)
        self.assertLessEqual(c.accounting()['total_bytes'],c.budget);self.assertEqual(len(c.entries),len(set(c.entries)))
    def test_request_observation_never_accesses_source_or_answer(self):
        c=AdaptiveDecoder(self.model,256<<10);c.bind(self.g.issued)
        with patch('experiments.knowledge_core_unification.hkb.joint.factual',side_effect=AssertionError('source during predictor')):
            for _ in range(32):c.observe(self.g.issued,(0,1))
        self.assertGreaterEqual(c.stats['plans'],3);self.assertLessEqual(c.accounting()['total_bytes'],c.budget)
    def test_same_layout_epoch_rebind_and_structural_change(self):
        c=AdaptiveDecoder(self.model,2<<20);old=AdaptiveSession(self.g.issued,c);k=self.keys[1];old.read_batch((k,))
        w=k[5];state={j:(p[1],p[2],p[0])for j,p in self.states[w].items()}
        self.g.write(tuple(Write(report('obs-'+w,group,w,state,revision=1,place=self.places[w]),0)for group in ('red','blue')))
        new=AdaptiveSession(self.g.issued,c);self.assertFalse(old.current());self.assertEqual(old.read_batch((k,))[0][0],'stale_or_pending')
        self.assertGreaterEqual(c.stats['same_layout_rebinds'],1);self.assertTrue(_same_field(new.read_batch((k,))[0][1],factual(self.g.owner,_probe(k)).paired))
        j=next(j for j in range(64)if j not in state);state[j]=(.2,.3,.5)
        self.g.write(tuple(Write(report('obs-'+w,group,w,state,revision=2,place=self.places[w]),1)for group in ('red','blue')))
        latest=AdaptiveSession(self.g.issued,c);self.assertTrue(_same_field(latest.read_batch((k,))[0][1],factual(self.g.owner,_probe(k)).paired))
        self.assertLessEqual(c.accounting()['total_bytes'],c.budget)
    def test_tiny_metadata_fallback_and_hard_work_refusal(self):
        c=AdaptiveDecoder(self.model,1,work_budget=32<<20);s=AdaptiveSession(self.g.issued,c)
        self.assertTrue(c.no_plan);self.assertEqual(c.accounting()['total_bytes'],0);self.assertEqual(s.read_batch((self.keys[0],))[0][0],'recovered')
        hard=AdaptiveDecoder(self.model,256<<10,work_budget=1);ss=AdaptiveSession(self.g.issued,hard)
        self.assertEqual(ss.read_batch((self.keys[0],))[0][0],'interference');self.assertGreater(hard.stats['refused'],0)
    def test_factor_failure_explicit_exact_fallback(self):
        c=AdaptiveDecoder(self.model,2<<20);s=AdaptiveSession(self.g.issued,c);p=self.g.issued.memory.pages[0];spec=Spec.from_page(p)
        c.assignments[spec.key]='dense'
        with patch.object(DenseFactor,'build',return_value=None):
            found=s.read_batch((p.slots[0].key,))[0]
        self.assertEqual(found[0],'recovered');self.assertGreater(c.stats['fallbacks'],0)
    def test_transient_implicit_never_retains_decoded_or_factor(self):
        c=AdaptiveDecoder(self.model,256<<10);s=AdaptiveSession(self.g.issued,c);p=self.g.issued.memory.pages[0];spec=Spec.from_page(p)
        c.assignments[spec.key]='walsh_transient'
        found=s.read_batch((p.slots[0].key,))[0]
        self.assertEqual(found[0],'recovered');self.assertNotIn(spec.key,c.entries)
        self.assertGreater(c.backend_stats['walsh_transient']['builds'],0)
        self.assertTrue(_same_field(found[1],factual(self.g.owner,_probe(p.slots[0].key)).paired))
    def test_direct_only_flat_carrier(self):
        b,states,places,_=make(22013,12,'skew');g=CompactGate(b,CodecPolicy(('sense',),22013,'flat','direct',200000,0,0),1000000)
        d=AdaptiveDecoder(self.model,256<<10);s=AdaptiveSession(g.issued,d);p=g.issued.memory.pages[0]
        self.assertTrue(d.flat);self.assertEqual(d.accounting()['total_bytes'],0);self.assertEqual(s.read_batch((p.slots[0].key,))[0][0],'recovered')
        c=AdaptiveDecoder(self.model,256<<10);c.bind(self.g.issued);self.assertIsNone(c.decode(p))
    def test_frozen_model_file_is_not_held(self):
        raw=json.loads(Path(__file__).with_name('model.json').read_text())
        self.assertNotIn(22021,{r[0]for r in raw['dev']});self.assertNotIn(22031,{r[0]for r in raw['dev']});self.assertNotIn(22039,{r[0]for r in raw['dev']});self.assertTrue(not {22041,22043,22047}&{r[0]for r in raw['dev']})
        raw['coefficients']['exact'][0]=-1
        with self.assertRaises(ValueError):CostModel.parse(raw)
if __name__=='__main__':unittest.main()
