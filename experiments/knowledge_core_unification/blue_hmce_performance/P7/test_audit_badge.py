"""Synthetic G6 audit tests only; actual source evidence separately verified."""
import base64,copy,json,tempfile,unittest,struct,hashlib,math
from pathlib import Path
import numpy as np
import audit_badge as a

class FakeBPE:
    # Used only to isolate provenance gate tests; actual BPE verified from pinned local assets separately.
    def source(self,ids,raw):return []
    def decode(self,ids):return list(a.cv.BADGES.values())[ids[0]-1] if ids else ''

def fixture_direct():
    meta={};held=[];base={};after={};i=0
    for ref,label in sorted(a.cv.BADGES.items()):
        for j in range(2):
            k=f'{ref}-{j}';held.append(k);meta[k]=dict(ref=ref,response=label,raw_sha='source'+k);base[k]=dict(exact=False,first_eventful=True);after[k]=dict(exact=False,eventless_decisions=0,learned_eos=True,first_eventful=True,native_receipt_sha='receipt'+k,owner_after='owner',decision_ids=[i,a.EOS]);i+=1
    return dict(meta=meta,held=held),base,after

def relation_fixture(known,all_labels=False):
    ss=a.cv.compact_inventory('badge');d=a.cv.DirectionV7(enabled=True,seed=3501);cert=d.enroll([s for s in ss if s.split in ('fit','cal')]);ids={v:i+1 for i,v in enumerate(a.cv.BADGES.values())};rows=[]
    for i,s in enumerate(ss):
        unknown=s.category=='unknown_ref_geometry';t=a.cross.teacher(s.raw,qualified_badges=known,unknown_ref=unknown);response=a.cv.BADGES[t.queried_ref]if all_labels and not unknown else t.response
        rows.append(dict(key=s.source_id,prompt=s.prompt,raw_sha=s.digest,source_split=s.split,category=s.category,template=s.template,split='train'if s.split in ('fit','cal')else'heldout',teacher_provenance=a.jround(t.__dict__),qualified_prior=t.response is not None,prompt_ids=[100+i],response=response,response_ids=[]if response is None else[ids[response]]))
    return dict(cases=rows,source_gate=a.jround(cert))

class TestBadge(unittest.TestCase):
 def test_pristine_and_two_template_gate(self):
  inv,base,after=fixture_direct()
  for k in ('R00-0','R00-1','R01-0','R02-0','R02-1','R03-0','R03-1'):after[k]['exact']=True
  base['R02-0']['exact']=True;after['R03-1']['eventless_decisions']=1
  known,detail=a.direct_criteria(inv,base,after);self.assertEqual(set(known),{'R00'});self.assertEqual(known['R00'][0],'amber');self.assertFalse(detail['R01']['passed']);self.assertFalse(detail['R02']['passed']);self.assertFalse(detail['R03']['passed'])
  body=[dict(raw_sha=inv['meta'][k]['raw_sha'],native_receipt=after[k]['native_receipt_sha'],owner=after[k]['owner_after'],actual=after[k]['decision_ids'])for k in ('R00-0','R00-1')];self.assertEqual(known['R00'][1],a.sha(json.dumps(body,sort_keys=True).encode()))
 def test_typed_data_digest_and_order(self):
  self.assertEqual(a.VOCAB_ORDER_SHA,'fb4797e1d0df6c4abe57194b37b89d779c1e13427a43a9679786dd7da403a47d')
  self.assertNotEqual(a.data_sha_json([True]),a.data_sha_json([1]));self.assertNotEqual(a.data_sha_json([0.]),a.data_sha_json([-0.]));self.assertEqual(a.data_sha_json({'a':1,'b':2}),a.data_sha_json({'b':2,'a':1}))
 def test_public_BPE_exact_anchor_bytes(self):
  b=a.BPE(Path('/tmp/lane1-ask-assets/data/gpt2/vocab.json'));x=[20984,27443,1006,371,405,13,6358,262,23009,3124,13];raw=b'Reference Clara ref R00. Report the badge color.';self.assertEqual(len(b.source(x,raw)),len(x));self.assertEqual(b.decode([36505]).strip(),'amber');self.assertNotIn(36505,x)
 def test_zero_only_actual_qualified_map(self):
  prior={'R00':('amber','a'*64)};r=relation_fixture(prior);inv=a.relation_inventory(r,prior,FakeBPE(),False)
  for z in inv['meta'].values():self.assertEqual(z['response']is not None,z['queried_ref']=='R00'and z['category']!='unknown_ref_geometry')
  tam=copy.deepcopy(r);x=next(z for z in tam['cases']if z['teacher_provenance']['queried_ref']=='R01');x['response']='pink';x['response_ids']=[2]
  with self.assertRaisesRegex(RuntimeError,'unsupported teacher'):a.relation_inventory(tam,prior,FakeBPE(),False)
 def test_stage3_supervisor_separate_from_prior(self):
  prior={'R00':('amber','a'*64)};r=relation_fixture(prior,True);inv=a.relation_inventory(r,prior,FakeBPE(),True)
  x=next(z for z in inv['meta'].values()if z['queried_ref']=='R01');self.assertEqual(x['response'],'pink');self.assertFalse(x['qualified_prior']);self.assertTrue(x['supervised_stage3']);self.assertIsNone(x['component_receipt'])
  self.assertTrue(all(z['response']is None for z in inv['meta'].values()if z['category']=='unknown_ref_geometry'))
 def test_partial_json_not_in_prefix_digest(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'synthetic.jsonl';p.write_bytes(b'{"stage":"start"}\n{"stage":');rows=list(a.prefix_read(p));self.assertEqual(len(rows),2);self.assertGreater(rows[-1][1]['trailing_partial_bytes'],0);self.assertEqual(rows[-1][1]['complete_prefix_sha256'],a.sha(b'{"stage":"start"}\n'))
if __name__=='__main__':unittest.main(verbosity=2)
