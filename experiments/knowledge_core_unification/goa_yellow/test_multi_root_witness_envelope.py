"""Actual multi-root regular selected witness envelope and strong controls."""
from dataclasses import asdict,replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns,process_time_ns
import json,os,struct,sys,unittest
from experiments.knowledge_core_unification.goa_yellow import multi_root_witness_envelope as M
from experiments.knowledge_core_unification.goa_yellow import multi_root_regular as B
from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core,OWNER
from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import FULL,S,fixture
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
from experiments.knowledge_core_unification.goa_yellow.regular_recursive import regular_recursive,verify_regular
from experiments.knowledge_core_unification.goa_yellow.recursive_handoff import recursive_envelope,RecursiveEnvelopeBudget
from experiments.knowledge_core_unification.goa_yellow.goa_native import cue_bytes,Request
ROOT=os.environ.get('GOA_HKB_ULTIMATE_CORE');OUT=os.environ.get('GOA_MULTI_ROOT_ENVELOPE_RESULTS')
ROWS=[];CAP=1000000;CB=CatalogBudget()
BIG=M.MultiRootEnvelopeBudget(max_roots=128,max_group_entries=16384,max_nodes=4096,max_receipts=2048,max_occurrences=16384,
    max_alternatives=8192,max_missing_guards=8192,max_path_steps=1024,max_law_metadata=8192,max_payload_bytes=1048576)
OLD=RecursiveEnvelopeBudget(max_nodes=512,max_receipts=256,max_occurrences=1024,max_alternatives=512,max_expansion_work=100000)
def raw(x):return json.dumps(x,default=lambda v:v.hex()if type(v)is bytes else (_ for _ in ()).throw(TypeError(type(v))),ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def status(x):return 'conditional_law'if x=='conditional'else x
def semalts(v):return tuple((a.object,status(a.status),a.rank)for a in v)
def cue(i):return cue_bytes(tuple(1. if j==i%64 else -0. if j==(i+1)%64 else 0. for j in range(64)))
def old_seal_payload(o):
    return ('goa.recursive.envelope.v1',o.proof_certificate,o.catalog_pin.catalog_digest,o.input64.hex(),o.selected,o.method,
            tuple((v.object,v.status,v.rank)for v in o.alternatives),
            tuple((n.original_id,(n.claim.subject,n.claim.predicate,n.claim.object),n.rank,n.kind,n.children,n.guard,n.law,n.receipt_indices)for n in o.nodes),
            tuple((l.fact.key,l.independence_group,l.occurrences)for l in o.receipts),o.missing_guards)

def selected_semantics_new(o,r,w):
    """Independent root traversal reconstructs every logical path and leaf."""
    out=[];lawrows=[];todo=[(r.root_node,(),'root_observed')]
    while todo:
        i,path,kind=todo.pop();n=o.nodes[i]
        if n.kind=='observed':
            for j,k in enumerate(n.receipt_indices):
                f=o.facts[k];out.append((path,kind,i,j,k,f.fact.key,f.domain,f.target_type,f.source_group))
        else:
            d=o.declarations[n.declaration]
            lawrows.append((path,(n.claim.subject,n.claim.predicate,n.claim.object),n.rank,d.key,d.head,d.path,d.guard,d.fit_source_groups,d.fit_versions))
            if n.guard is not None:todo.append((n.guard,path+(-1,),'guard'))
            for j,k in reversed(tuple(enumerate(n.children))):todo.append((k,path+(j,),'premise'))
    assert tuple((u.ordinal,u.kind,u.node,u.receipt_ordinal,u.fact_index)for u in r.receipt_uses)==tuple((i,k,n,j,f)for i,(_,k,n,j,f,*_)in enumerate(out))
    return tuple((p,k,j,f,d,t,g)for p,k,i,j,k2,f,d,t,g in out),tuple(lawrows)

def selected_semantics_old(o,w):
    out=[];lawrows=[];by={x.node:x for x in o.law_uses};todo=[(o.root,(),'root_observed')]
    while todo:
        i,path,kind=todo.pop();n=o.nodes[i]
        if n.kind=='observed':
            for j,k in enumerate(n.receipt_indices):
                f=o.receipts[k];role=w.schema[f.fact.predicate]
                out.append((path,kind,j,f.fact.key,role.domain,role.target,f.independence_group))
        else:
            d=by[i];lawrows.append((path,(n.claim.subject,n.claim.predicate,n.claim.object),n.rank,d.law,d.head,d.path,d.guard,d.fit_groups,d.fit_versions))
            if n.guard is not None:todo.append((n.guard,path+(-1,),'guard'))
            for j,k in reversed(tuple(enumerate(n.children))):todo.append((k,path+(j,),'premise'))
    return tuple(out),tuple(lawrows)

@unittest.skipUnless(ROOT,'requires actual pinned HKB')
class TestMultiRootEnvelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before=frozenset(n for n in sys.modules if n.startswith(('ziwago','torch')))
        cls.h=load_core(ROOT);cls.b=bind_hkb_read(cls.h.read)
    @classmethod
    def tearDownClass(cls):
        assert not (frozenset(n for n in sys.modules if n.startswith(('ziwago','torch')))-cls.before)
    def solve(self,w,qs,ls,method='packed'):
        p,_=caller_catalog_pin(self.b,w,ls,owner=OWNER,context=S)
        a=B.certified_multi_root_regular_read(self.b,w,p,qs,ls,method=method,total_work_units=CAP,budget=FULL)
        self.assertTrue(a.complete,a.reason);return a,p
    def build(self,w,qs,ls,p,result,sel,**kw):
        opts=dict(expected_world=w,selections=sel,total_work_units=CAP,budget=FULL,envelope_budget=BIG);opts.update(kw)
        return M.build_multi_root_envelope(self.b,w,p,qs,ls,result,**opts)
    def verify(self,w,qs,ls,p,result,sel,o,**kw):
        opts=dict(expected_world=w,selections=sel,total_work_units=CAP,budget=FULL,envelope_budget=BIG);opts.update(kw)
        return M.verify_multi_root_envelope(self.b,w,p,qs,ls,result,o,**opts)
    def overlap(self,n,L,common=True):
        terminal=n+L;target=terminal+1;other=target+1
        edges=[(i,n)for i in range(n)]+[(i,i+1)for i in range(n,terminal)]
        # Distinct repeated actual Fact IDs in same slot/source group,
        # selected traversal repeats them across roots, not independence.
        if n>=4:edges.extend(((n,n+1),)*3)
        w,q,ls=fixture(self.h,other+1,edges,direction='right',seed=False,guarded=True,
                       guards=tuple((i,'yes')for i in range(terminal)),
                       extra=((f'x{terminal}','reach',f'x{target}','same-terminal'),('x0','reach',f'x{other}','root-observed-alternate')))
        qs=tuple(Query(f'x{i}','reach')for i in range(n));ss=tuple(M.RootSelection(q,f'x{target}',cue(0 if common else i))for i,q in enumerate(qs))
        return w,qs,ls,ss
    def disjoint(self,n,L):
        stride=L+2;starts=tuple(i*stride for i in range(n))
        edges=[(i,i+1)for start in starts for i in range(start,start+L)]
        guards=tuple((i,'yes')for start in starts for i in range(start,start+L))
        w,q,ls=fixture(self.h,n*stride,edges,direction='right',seed=False,guarded=True,guards=guards,
                       extra=tuple((f'x{s+L}','reach',f'x{s+L+1}','same-terminal-group')for s in starts))
        qs=tuple(Query(f'x{i}','reach')for i in starts);ss=tuple(M.RootSelection(q,f'x{s+L+1}',cue(i))for i,(q,s)in enumerate(zip(qs,starts,strict=True)))
        return w,qs,ls,ss
    def mixed(self):
        w,q,ls=fixture(self.h,8,[(0,2),(1,2),(2,3),(3,2),(4,5)],direction='right',seed=False,guarded=True,
            guards=((0,'yes'),(1,'yes'),(2,'yes'),(3,'yes')),extra=(('x0','reach','x6','actual-root-a'),('x1','reach','x7','actual-root-b'),
            ('x2','reach','x6','actual-shared'),('x3','reach','x5','actual-shared-other'),('x5','reach','x4','actual-disjoint')))
        qs=tuple(Query(f'x{i}','reach')for i in (0,1,2,4));ss=tuple(M.RootSelection(q,z,cue(0))for q,z in zip(qs,('x5','x5','x6',None),strict=True))
        return w,qs,ls,ss
    def old_batch(self,w,qs,ls,p,result,sel,mode,measure=True):
        out=[];work=fullbytes=certbytes=sealbytes=0;nodes=facts=uses=0;view_work=read_work=verify_work=expand_work=0
        for s in sel:
            if mode=='export':
                x=B.export_multi_root_view(result,s.query,total_work_units=CAP,budget=FULL);self.assertTrue(x.complete,x.reason)
                view=x.view;work+=x.work;view_work+=x.work
            else:
                view=regular_recursive(self.b,w,p,s.query,ls,budget=FULL,catalog_budget=CB)
                self.assertTrue(view.complete,view.reason);work+=view.work;read_work+=view.work
            if s.selected_object is None:
                v=verify_regular(self.b,w,ls,view,pin=p,query=s.query,budget=FULL,catalog_budget=CB)
                self.assertTrue(v.ok and view.status=='unknown'and not view.values)
                work+=v.work;verify_work+=v.work
                # Explicit same semantic unknown diagnostic metadata only;
                # legacy stock envelope correctly has no selected witness.
                d=dict(query=asdict(s.query),status=view.status,alternatives=(),missing_guards=view.missing_guards,input64=s.input64)
                if measure:fullbytes+=len(raw(d))
                out.append((view,None));continue
            o=recursive_envelope(self.b,w,p,s.query,ls,view,selected_object=s.selected_object,cue64=struct.unpack('<64d',s.input64),
                    verification_budget=FULL,catalog_budget=CB,envelope_budget=OLD)
            if measure:
                cb=raw(asdict(view));sb=raw(old_seal_payload(o))
                self.assertEqual(sha256(cb).hexdigest(),o.proof_certificate);self.assertEqual(sha256(sb).hexdigest(),o.seal)
                certbytes+=len(cb);sealbytes+=len(sb);fullbytes+=len(raw(asdict(o)))
                nodes+=len(o.nodes);facts+=len(o.receipts);uses+=len(selected_semantics_old(o,w)[0])
            work+=o.verification_work+o.expansion_work;verify_work+=o.verification_work;expand_work+=o.expansion_work;out.append((view,o))
        return out,dict(reported_work=work,view_projection_work=view_work,root_read_work=read_work,verification_work=verify_work,expansion_work=expand_work,full_envelope_bytes=fullbytes,unmetered_full_result_hash_bytes=certbytes,
            unmetered_seal_hash_bytes=sealbytes,nodes=nodes,distinct_fact_rows_per_root_sum=facts,occurrences=uses)
    def compare(self,w,qs,ls,p,result,sel,new,old,exact=True):
        same=0
        for r,s,(view,o)in zip(new.roots,sel,old,strict=True):
            self.assertEqual(r.query,s.query);self.assertEqual(new.cues[r.cue_index],s.input64)
            self.assertEqual(r.status,view.status);self.assertEqual(semalts(r.alternatives),semalts(view.values));self.assertEqual(r.missing_guards,view.missing_guards)
            if o is None:
                self.assertIsNone(r.root_node);self.assertIsNone(r.selected);self.assertFalse(r.receipt_uses);continue
            self.assertEqual((r.selected,r.selected_status,r.selected_rank),(o.selected,status(o.selected_status),o.selected_rank))
            self.assertEqual(new.cues[r.cue_index],o.input64)
            ma=selected_semantics_new(new,r,w);mb=selected_semantics_old(o,w)
            if ma==mb:same+=1
            if exact:self.assertEqual(ma,mb,(r.query,r.selected))
        return same
    def test_predeclared_overlap_disjoint_mixed_strong_controls(self):
        cases=[('single',self.overlap(1,4)),('overlap2',self.overlap(2,5)),('overlap4',self.overlap(4,8)),('overlap8',self.overlap(8,12)),
               ('overlap16',self.overlap(16,16)),('overlap8_distinct_cues',self.overlap(8,12,False)),('disjoint4',self.disjoint(4,4)),
               ('disjoint8',self.disjoint(8,8)),('mixed_unknown_observed',self.mixed())]
        for label,(w,qs,ls,sel)in cases:
            a,p=self.solve(w,qs,ls);r=self.build(w,qs,ls,p,a.result,sel);self.assertIsNotNone(r.envelope,(label,r.reason));o=r.envelope
            self.assertFalse(any((o.execution_permitted,o.write_permitted,o.source_authenticated,o.hkb_support_qualified,o.empirical_law_authority,o.current_native_cut_authenticated,o.candidate_mapping_verified,o.production_association_permitted)))
            self.assertEqual(r.work,r.verification_work+r.index_work+r.selected_export_work+r.seal_work+r.unreceipted_phase_grant)
            old,ex=self.old_batch(w,qs,ls,p,a.result,sel,'export');same=self.compare(w,qs,ls,p,a.result,sel,o,old)
            direct,di=self.old_batch(w,qs,ls,p,a.result,sel,'direct');direct_same=self.compare(w,qs,ls,p,a.result,sel,o,direct,exact=False)
            check=self.verify(w,qs,ls,p,a.result,sel,o);self.assertTrue(check.ok,check.reason)
            nsel=sum(x.selected_object is not None for x in sel)
            self.assertEqual(same,nsel)
            nuses=sum(len(x.receipt_uses)for x in o.roots)
            self.assertEqual(nuses,ex['occurrences']);self.assertLessEqual(len(o.facts),ex['distinct_fact_rows_per_root_sum']);self.assertLessEqual(len(o.nodes),ex['nodes'])
            ROWS.append(dict(case=label,roots=len(qs),selected=nsel,unknown=len(qs)-nsel,distinct_cues=len(o.cues),
                batch_read_work=a.read_work,batch_verification_work=a.verification_work,batch_product_states=a.result.product_states,
                batch_root_state_incidence=a.result.root_state_incidence,shared_nodes=len(o.nodes),distinct_actual_facts=len(o.facts),
                distinct_law_declarations=len(o.declarations),ordered_actual_occurrences=nuses,export_exact_selected_paths=same,direct_exact_selected_paths=direct_same,
                all_alternatives_status_rank_exact=True,new_build_work=r.work,new_batch_reverify_work=r.verification_work,
                new_index_work=r.index_work,new_selected_export_work=r.selected_export_work,new_seal_work=r.seal_work,new_verify_work=check.work,
                new_positional_payload_bytes=o.sealed_payload_bytes,new_full_envelope_json_bytes=len(raw(asdict(o))),
                old_export=ex,old_direct=di))
            if label=='mixed_unknown_observed':
                self.assertEqual(o.roots[2].selected_status,'observed');self.assertEqual(o.roots[2].selected_rank,0)
                self.assertEqual(o.roots[3].missing_guards,(('x4','g'),))
    def test_caps_authority_wrong_roots_and_current(self):
        w,qs,ls,sel=self.mixed();a,p=self.solve(w,qs,ls);r=self.build(w,qs,ls,p,a.result,sel);o=r.envelope;self.assertIsNotNone(o)
        c=self.verify(w,qs,ls,p,a.result,sel,o);self.assertTrue(c.ok)
        for cap in (0,1,512,r.work//2,r.work-1):
            z=self.build(w,qs,ls,p,a.result,sel,total_work_units=cap);self.assertIsNone(z.envelope);self.assertLessEqual(z.work,cap)
            self.assertEqual(z.work,z.verification_work+z.index_work+z.selected_export_work+z.seal_work+z.unreceipted_phase_grant)
        self.assertEqual(self.build(w,qs,ls,p,a.result,sel,total_work_units=r.work),r)
        self.assertTrue(self.verify(w,qs,ls,p,a.result,sel,o,total_work_units=c.work).ok)
        self.assertFalse(self.verify(w,qs,ls,p,a.result,sel,o,total_work_units=c.work-1).ok)
        limits=(('max_roots',1),('max_group_entries',1),('max_nodes',1),('max_receipts',1),('max_occurrences',1),('max_alternatives',1),
                ('max_path_steps',1),('max_law_metadata',1),('max_payload_bytes',o.sealed_payload_bytes-1))
        for k,v in limits:
            z=self.build(w,qs,ls,p,a.result,sel,envelope_budget=replace(BIG,**{k:v}));self.assertIsNone(z.envelope,(k,z.reason))
        self.assertEqual(self.build(w,qs,ls,p,a.result,sel,envelope_budget=replace(BIG,max_payload_bytes=o.sealed_payload_bytes)),r)
        for s in (tuple(reversed(sel)),sel[:-1],(replace(sel[0],selected_object=None),*sel[1:]),(replace(sel[0],selected_object='nonsense'),*sel[1:]),(*sel[:-1],replace(sel[-1],selected_object='x5')),(replace(sel[0],input64=sel[0].input64[:-1]),*sel[1:])):
            self.assertIsNone(self.build(w,qs,ls,p,a.result,s).envelope)
        clone=self.h.Map.load(w.dump());self.assertEqual(clone.version,w.version)
        self.assertFalse(self.verify(clone,qs,ls,p,a.result,sel,o,expected_world=w).ok)
        moved=w.revise(add=(self.h.Fact('external','foreign','x0','edge','x1','source'),))
        self.assertFalse(self.verify(moved,qs,ls,p,a.result,sel,o).ok)
        aba=moved.revise(retract=('external',));self.assertEqual(aba.version,w.version)
        self.assertFalse(self.verify(aba,qs,ls,p,a.result,sel,o,expected_world=w).ok)
        for bad in (replace(a.result,link_groups=(replace(a.result.link_groups[0],roots=2),*a.result.link_groups[1:])),
                    replace(a.result,roots=(replace(a.result.roots[0],values=()),*a.result.roots[1:])),
                    replace(a.result,execution_permitted=0)):
            self.assertIsNone(self.build(w,qs,ls,p,bad,sel).envelope)
        self.assertIsNone(M.build_multi_root_envelope(replace(self.b),w,p,qs,ls,a.result,expected_world=w,selections=sel,total_work_units=CAP,budget=FULL,envelope_budget=BIG).envelope)
        changes=(replace(o,source_authenticated=True),replace(o,execution_permitted=0),replace(o,cues=(bytes(512),)),
                 replace(o,roots=(replace(o.roots[0],query=o.roots[1].query),*o.roots[1:])),
                 replace(o,roots=(replace(o.roots[0],root_node=o.roots[1].root_node),*o.roots[1:])),
                 replace(o,roots=(replace(o.roots[0],receipt_uses=tuple(reversed(o.roots[0].receipt_uses))),*o.roots[1:])),
                 replace(o,roots=(replace(o.roots[0],alternatives=o.roots[0].alternatives[:-1]),*o.roots[1:])),
                 replace(o,roots=(replace(o.roots[0],terminal_to_root_link_groups=tuple(reversed(o.roots[0].terminal_to_root_link_groups))),*o.roots[1:])),
                 replace(o,facts=(replace(o.facts[0],source_group='external'),*o.facts[1:])),
                 replace(o,declarations=(replace(o.declarations[0],guard=None),*o.declarations[1:])),
                 replace(o,nodes=(replace(o.nodes[0],rank=19),*o.nodes[1:])),
                 replace(o,seal='0'*64),replace(o,nodes=(replace(o.nodes[0],rank=False),*o.nodes[1:])),
                 replace(o,roots=(replace(o.roots[0],receipt_uses=(replace(o.roots[0].receipt_uses[0],ordinal=False),*o.roots[0].receipt_uses[1:])),*o.roots[1:])))
        for j,z in enumerate(changes):
            self.assertFalse(self.verify(w,qs,ls,p,a.result,sel,z).ok,j)
        with self.assertRaisesRegex(ValueError,'bounded ordered fact pins'):
            Request(o.snapshot,o.cues[0],'wrong_type','derived',1.,(o,),o.seal)
        # All-unknown current root batch is not a selected witness.
        w,q,ls=fixture(self.h,3,[],direction='right',seed=False,extra=(('x2','reach','x1','unrelated'),))
        qq=(Query('x0','reach'),Query('x1','reach'));z,p=self.solve(w,qq,ls)
        self.assertTrue(all(not v.values for v in z.result.roots))
        self.assertIsNone(self.build(w,qq,ls,p,z.result,tuple(M.RootSelection(q,None,cue(0))for q in qq)).envelope)
        ROWS.append(dict(control='bounded_current_tamper',exact_build_work=r.work,exact_verify_work=c.work,exact_payload_bytes=o.sealed_payload_bytes,
                         smaller_work_caps=5,explicit_shape_caps=len(limits),invalid_selections=6,forged_envelopes=len(changes),all_unknown_refused=True,
                         stale_cold_aba_binding_root_mask_refused=True,no_partial=True))
    def test_current_fit_exposed_source_and_missing_guards(self):
        w,qs,ls,sel=self.mixed()
        ls=tuple(replace(l,sources=('e0','e1'),fit_versions=((S,w.scope_versions[S]),))for l in ls)
        a,p=self.solve(w,qs,ls);r=self.build(w,qs,ls,p,a.result,sel);o=r.envelope;self.assertIsNotNone(o,r.reason)
        self.assertTrue(all(d.fit_source_groups==('e0','e1')and d.fit_versions==((S,w.scope_versions[S]),)for d in o.declarations))
        self.assertFalse(o.empirical_law_authority or o.hkb_support_qualified)
        n=w.revise(add=(self.h.Fact('external-same-scope',S,'x7','edge','x6','fresh'),))
        self.assertFalse(self.verify(n,qs,ls,p,a.result,sel,o).ok)
        # Actual reached source subclass same canonical content, must refuse
        # before any overridden source property read after construction.
        calls=[]
        class Spoof(self.h.Fact):
            def __getattribute__(self,k):
                if k=='source':calls.append(k)
                return super().__getattribute__(k)
        n=self.h.Map(w.entities,w.roles,tuple(Spoof(**vars(f))if f.key=='f0'else f for f in w.facts))
        self.assertEqual(n.version,w.version);calls.clear()
        z=self.build(n,qs,ls,p,a.result,sel);self.assertIsNone(z.envelope);self.assertFalse(calls)
        self.assertIn('noncanonical_actual_fact_type',z.reason)
        # Different literal, valid cue at same current root retains typed
        # proof but changes envelope cue table and seal; no inferred identity.
        changed=(replace(sel[0],input64=cue(12)),*sel[1:])
        v=self.build(w,qs,ls,p,a.result,changed);self.assertIsNotNone(v.envelope)
        self.assertNotEqual(v.envelope.seal,o.seal);self.assertEqual(v.envelope.facts,o.facts);self.assertEqual(v.envelope.nodes,o.nodes)
        self.assertFalse(self.verify(w,qs,ls,p,a.result,changed,o).ok)
        # Two complete unknown roots with separate missing guards retained
        # alongside one selected conditional witness. Aggregate missing cap.
        w,q,ls=fixture(self.h,6,[(0,1)],direction='right',seed=False,guarded=True,guards=((0,'yes'),),
                       extra=(('x1','reach','x2','actual-terminal'),))
        qs=tuple(Query(f'x{i}','reach')for i in(0,3,4))
        a,p=self.solve(w,qs,ls);sel=(M.RootSelection(qs[0],'x2',cue(0)),M.RootSelection(qs[1],None,cue(1)),M.RootSelection(qs[2],None,cue(2)))
        v=self.build(w,qs,ls,p,a.result,sel);self.assertIsNotNone(v.envelope,v.reason)
        self.assertGreaterEqual(sum(len(x.missing_guards)for x in v.envelope.roots),2)
        self.assertIsNone(self.build(w,qs,ls,p,a.result,sel,envelope_budget=replace(BIG,max_missing_guards=1)).envelope)
        ROWS.append(dict(control='actual_fit_source_missing',fit_current_declaration_metadata=True,stale_fit_refused=True,
            same_content_exposed_fact_subclass_refused=True,spoof_property_reads=0,valid_cue_changes_only_metadata_and_seal=True,
            unknown_roots=2,aggregate_missing_cap_refused=True))
    def test_paired_cpu_descriptive(self):
        for label,(w,qs,ls,sel)in [('overlap8',self.overlap(8,12)),('disjoint8',self.disjoint(8,8))]:
            a,p=self.solve(w,qs,ls);r=self.build(w,qs,ls,p,a.result,sel);self.assertIsNotNone(r.envelope)
            def batch_then_envelope():
                z=B.certified_multi_root_regular_read(self.b,w,p,qs,ls,method='packed',total_work_units=CAP,budget=FULL)
                assert z.complete
                return self.build(w,qs,ls,p,z.result,sel)
            fs={'shared_envelope':lambda:self.build(w,qs,ls,p,a.result,sel),'shared_batch_then_envelope':batch_then_envelope,
                'separate_export':lambda:self.old_batch(w,qs,ls,p,a.result,sel,'export',measure=False),
                'separate_direct':lambda:self.old_batch(w,qs,ls,p,a.result,sel,'direct',measure=False)}
            wall={k:[]for k in fs};cpu={k:[]for k in fs}
            for i in range(9):
                ks=tuple(fs);ks=ks if i%2==0 else ks[::-1]
                for k in ks:
                    start=perf_counter_ns();cp=process_time_ns();z=fs[k]();cpu[k].append(process_time_ns()-cp);wall[k].append(perf_counter_ns()-start)
                    self.assertTrue(z.envelope is not None if k.startswith('shared_')else len(z[0])==len(qs))
            ROWS.append(dict(control='descriptive_timing',case=label,repetitions=9,median_wall_ns={k:median(v)for k,v in wall.items()},
                             median_cpu_ns={k:median(v)for k,v in cpu.items()},all_wall_ns=wall,all_cpu_ns=cpu))

if __name__=='__main__':
    assert not any(n.startswith(('ziwago','torch'))for n in sys.modules),'fresh source-only run imported native'
    s=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestMultiRootEnvelope))
    if OUT:Path(OUT).write_text(json.dumps(dict(tests_run=s.testsRun,success=s.wasSuccessful(),skips=len(s.skipped),
        batch_source_sha=sha256(Path(B.__file__).read_bytes()).hexdigest(),rows=ROWS),indent=2)+'\n')
    assert not any(n.startswith(('ziwago','torch'))for n in sys.modules)
    sys.exit(0 if s.wasSuccessful() and not s.skipped else 1)
