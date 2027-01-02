"""Actual source explanation exact reconstruction, compression and current checks."""
from dataclasses import replace
import json
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_batch import SourceExclusionRequest,qualify_nested_source_batch
from .source_explanation_codec import (ExplanationBudget,encode_source_explanations,
                                       decode_source_explanations)
from .source_explanation_verify import verify_source_explanations_current
from .test_nested_source_independence import fixture
from .benchmark_nested_source_batch import signed_groups


class ActualExplanationCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def setup(self,n=6,partial=False,common=False):
        w,laws,q=fixture(self.c,nheads=8)
        if common:laws=tuple(replace(l,sources=("common-fit",)) for l in laws)
        w,laws=signed_groups(self.c,w,laws)
        headgroups=tuple(dict.fromkeys(f.source for f in w.lookup("scope","a","h")))
        reqs=tuple(SourceExclusionRequest(f"request-{i}",() if i%2==0 else (headgroups[i%len(headgroups)],),
                   pairwise_distinct_leaves=False if common else bool(i%3==0),
                   max_work_units=1 if partial and i==0 else None) for i in range(n))
        pin=caller_catalog_pin(self.b,w,laws,owner="owner",context="scope")[0]
        cat=issue_law_catalog(self.b,w,laws,pin).catalog
        kw=dict(binding=self.b,catalog=cat,pin=pin,laws=laws)
        batch=qualify_nested_source_batch(w,q,reqs,total_work_units=1000000,**kw)
        self.assertTrue(batch.final_current_pin_verified)
        return w,laws,q,reqs,kw,batch
    def check_equal(self,d,batch):
        self.assertEqual(len(d.requests),len(batch.outcomes))
        self.assertEqual(d.header.pin,batch.base.read.selection.pin)
        self.assertEqual(d.batch_status,batch.status)
        self.assertEqual(d.batch_reason,batch.reason)
        self.assertEqual(d.base_work,batch.base_work)
        self.assertEqual(d.strict_base_reads,batch.strict_base_reads)
        for x,o in zip(d.requests,batch.outcomes):
            self.assertEqual(x.request,o.request)
            self.assertEqual((x.status,x.reason,x.producer_mode,x.table_mode,x.producer_work,x.table_work,x.witness_work),
                             (o.status,o.reason,o.producer_mode,o.table_mode,o.producer_work,o.table_work,o.witness_work))
            if o.diagnostic is not None:
                self.assertEqual(x.nodes,o.diagnostic.nodes)
                self.assertEqual(x.candidates,o.diagnostic.candidates)
                self.assertEqual(x.unobserved_conditional_values,o.diagnostic.unobserved_conditional_values)
                self.assertEqual(x.diagnostic_reason,o.diagnostic.reason)
            else:
                self.assertIsNone(x.diagnostic_reason)
                self.assertEqual(x.nodes,())
                self.assertEqual(x.candidates,())
    def verify(self,d,w,q,reqs,kw,cap=1000000):
        return verify_source_explanations_current(d,w,q,reqs,total_work_units=cap,**kw)
    def wire(self,x):
        return json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()
    def test_exact_all_modes_and_deterministic_structural_sharing(self):
        w,laws,q,reqs,kw,batch=self.setup()
        decoded=[];sizes={}
        for mode in ("full","nodes","shared"):
            e=encode_source_explanations(batch,mode=mode)
            self.assertTrue(e.ok);self.assertEqual(e.wire_bytes,len(e.data))
            self.assertEqual(e.data,encode_source_explanations(batch,mode=mode).data)
            d=decode_source_explanations(e.data)
            self.assertTrue(d.ok);self.check_equal(d.explanation,batch)
            decoded.append(d.explanation);sizes[mode]=e.wire_bytes
            v=self.verify(d.explanation,w,q,reqs,kw)
            self.assertTrue(v.ok);self.assertEqual(v.verified_successful_requests,len(reqs))
            self.assertFalse(v.hkb_support_qualified)
        self.assertEqual(decoded[0],decoded[1]);self.assertEqual(decoded[1],decoded[2])
        self.assertLess(sizes["shared"],sizes["full"])
    def test_ambiguous_duplicate_structural_local_ids_exact_reconstruction(self):
        w,laws,q,reqs,kw,batch=self.setup(common=True)
        oi=None;pair=None
        for i,out in enumerate(batch.outcomes):
            if out.diagnostic is None:continue
            groups={}
            for c in out.diagnostic.candidates:
                if c.root_node is not None:groups.setdefault(c.root_node,[]).append(c)
            pair=next((x for x in groups.values() if len(x)>1),None)
            if pair:oi=i;break
        self.assertIsNotNone(oi)
        out=batch.outcomes[oi];d=out.diagnostic
        root=pair[0].root_node
        by={x.id:x for x in d.nodes};used=set();queue=[root]
        while queue:
            k=queue.pop()
            if k in used:continue
            used.add(k);queue.extend(by[k].children)
        # Clone a whole valid witness subtree with distinct local node IDs.
        # Both roots remain actually referenced, so no unreferenced nodes.
        mapping={};clones=[];nextid=max(by)+1
        for n in d.nodes:
            if n.id in used:
                mapping[n.id]=nextid
                clones.append(replace(n,id=nextid,children=tuple(mapping[k] for k in n.children)))
                nextid+=1
        cs=tuple(replace(c,root_node=mapping[root]) if c==pair[0] else c for c in d.candidates)
        changed=replace(d,candidates=cs,nodes=d.nodes+tuple(clones))
        new=replace(batch,outcomes=tuple(replace(x,diagnostic=changed) if j==oi else x
                                        for j,x in enumerate(batch.outcomes)))
        for mode in ("nodes","shared"):
            e=encode_source_explanations(new,mode=mode);self.assertTrue(e.ok)
            de=decode_source_explanations(e.data);self.assertTrue(de.ok)
            self.check_equal(de.explanation,new)
            self.assertTrue(self.verify(de.explanation,w,q,reqs,kw).ok)
    def test_partial_original_request_exact_not_qualified(self):
        w,laws,q,reqs,kw,batch=self.setup(partial=True)
        self.assertEqual(batch.complete_requests,len(reqs)-1)
        d=decode_source_explanations(encode_source_explanations(batch).data)
        self.assertTrue(d.ok);self.check_equal(d.explanation,batch)
        v=self.verify(d.explanation,w,q,reqs,kw)
        self.assertTrue(v.ok);self.assertFalse(v.all_requests_qualified)
        self.assertEqual(v.verified_successful_requests,len(reqs)-1)
    def test_full_source_version_and_law_signature_tamper(self):
        w,laws,q,reqs,kw,batch=self.setup()
        e=encode_source_explanations(batch)
        x=json.loads(e.data);x[4][0][5]="forged-source"
        d=decode_source_explanations(self.wire(x));self.assertTrue(d.ok)
        self.assertFalse(self.verify(d.explanation,w,q,reqs,kw).ok)
        x=json.loads(e.data);x[4][0][6]="f"*64
        self.assertFalse(decode_source_explanations(self.wire(x)).ok)
        x=json.loads(e.data);x[5][0][4]=["forged-fit-source"]
        d=decode_source_explanations(self.wire(x));self.assertTrue(d.ok)
        self.assertFalse(self.verify(d.explanation,w,q,reqs,kw).ok)
        x=json.loads(e.data);x[2][3]="f"*64
        self.assertFalse(decode_source_explanations(self.wire(x)).ok)
    def test_candidate_omission_negative_forgery_and_request_identity(self):
        w,laws,q,reqs,kw,batch=self.setup()
        d=decode_source_explanations(encode_source_explanations(batch).data).explanation
        ex=d.requests[0]
        bad=replace(d,requests=(replace(ex,candidates=ex.candidates[:-1]),*d.requests[1:]))
        self.assertFalse(self.verify(bad,w,q,reqs,kw).ok)
        cs=tuple(replace(c,status="no_independent_derivation",root_node=None,
                         leaf_groups=(),selected_fit_groups=()) if c.root_node is not None else c for c in ex.candidates)
        bad=replace(d,requests=(replace(ex,candidates=cs,nodes=()),*d.requests[1:]))
        self.assertFalse(self.verify(bad,w,q,reqs,kw).ok)
        wrong=(replace(reqs[0],caller_exclusions=("forged",)),*reqs[1:])
        self.assertFalse(self.verify(d,w,q,wrong,kw).ok)
    def test_exact_codec_and_external_budget_boundaries(self):
        w,laws,q,reqs,kw,batch=self.setup(n=2)
        e=encode_source_explanations(batch);self.assertTrue(e.ok)
        self.assertFalse(encode_source_explanations(batch,budget=ExplanationBudget(max_work_units=e.work_units-1)).ok)
        self.assertTrue(encode_source_explanations(batch,budget=ExplanationBudget(max_work_units=e.work_units)).ok)
        self.assertFalse(encode_source_explanations(batch,budget=ExplanationBudget(max_wire_bytes=e.wire_bytes-1)).ok)
        d=decode_source_explanations(e.data);self.assertTrue(d.ok)
        self.assertFalse(decode_source_explanations(e.data,budget=ExplanationBudget(max_work_units=d.work_units-1)).ok)
        self.assertTrue(decode_source_explanations(e.data,budget=ExplanationBudget(max_work_units=d.work_units)).ok)
        self.assertFalse(decode_source_explanations(e.data,budget=ExplanationBudget(max_wire_bytes=e.wire_bytes-1)).ok)
        self.assertFalse(decode_source_explanations(e.data[:-1]).ok)
        self.assertFalse(decode_source_explanations(e.data,budget=ExplanationBudget(max_nodes=0)).ok)
        v=self.verify(d.explanation,w,q,reqs,kw);self.assertTrue(v.ok)
        self.assertFalse(self.verify(d.explanation,w,q,reqs,kw,cap=v.work_units-1).ok)
        self.assertTrue(self.verify(d.explanation,w,q,reqs,kw,cap=v.work_units).ok)
    def test_bad_local_global_ids_and_unused_dictionaries_rejected(self):
        w,laws,q,reqs,kw,batch=self.setup()
        x=json.loads(encode_source_explanations(batch,mode="nodes").data)
        local=x[9][0][3]
        if len(local)>1:
            local[1][0]=local[0][0]
            self.assertFalse(decode_source_explanations(self.wire(x)).ok)
        x=json.loads(encode_source_explanations(batch).data)
        x[7].append(["unreferenced-group"])
        self.assertFalse(decode_source_explanations(self.wire(x)).ok)
        x=json.loads(encode_source_explanations(batch).data)
        x[6].append(x[6][0])
        self.assertFalse(decode_source_explanations(self.wire(x)).ok)
    def test_stale_actual_map_and_wrong_scope_refuse_external(self):
        w,laws,q,reqs,kw,batch=self.setup()
        d=decode_source_explanations(encode_source_explanations(batch).data).explanation
        w2=w.revise(retract=("head-0",))
        self.assertFalse(self.verify(d,w2,q,reqs,kw).ok)
        p2=caller_catalog_pin(self.b,w2,laws,owner="owner",context="scope")[0]
        cat2=issue_law_catalog(self.b,w2,laws,p2).catalog
        self.assertFalse(self.verify(d,w2,q,reqs,dict(kw,catalog=cat2,pin=p2)).ok)
