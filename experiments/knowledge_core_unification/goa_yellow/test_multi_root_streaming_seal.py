"""Actual exact canonical multi-root seal alternative, no native/authority."""
import gc,json,os,sys,tracemalloc,unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns,process_time_ns
from unittest.mock import patch
from experiments.knowledge_core_unification.goa_yellow import multi_root_witness_envelope as M
from experiments.knowledge_core_unification.goa_yellow import multi_root_streaming_seal as S
from experiments.knowledge_core_unification.goa_yellow import multi_root_regular as B
from experiments.knowledge_core_unification.goa_yellow import test_multi_root_witness_envelope as old
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin

OUT=os.environ.get('GOA_MULTI_ROOT_STREAMING_RESULTS')
ROWS=[]
def args(o):return (o.snapshot,o.catalog_pin,o.cues,o.facts,o.declarations,o.nodes,o.roots)
def legacy(o,work=old.CAP,cap=None):
    m=M._Meter(work);h,n=M._seal(M._payload(*args(o)),m,old.BIG.max_payload_bytes if cap is None else cap)
    return h,n,m.work
def stream(o,work=old.CAP,cap=None):
    m=M._Meter(work);h,n,s=S._streaming_seal(*args(o),m,old.BIG.max_payload_bytes if cap is None else cap)
    return h,n,m.work,s

class _RecordingDigest:
    """Test-only independent byte capture, never production stream sink."""
    def __init__(self):self.data=bytearray();self.calls=0
    def update(self,raw):self.data.extend(raw);self.calls+=1
    def hexdigest(self):return sha256(self.data).hexdigest()

def peak(fn,reps=3):
    vals=[]
    for _ in range(reps):
        gc.collect();tracemalloc.start()
        try:z=fn();vals.append(tracemalloc.get_traced_memory()[1])
        finally:tracemalloc.stop()
    return vals

def timing(funcs,reps=21):
    wall={k:[]for k in funcs};cpu={k:[]for k in funcs}
    for i in range(reps):
        keys=tuple(funcs);keys=keys if i%2==0 else keys[::-1]
        for k in keys:
            start=perf_counter_ns();cp=process_time_ns();z=funcs[k]();cpu[k].append(process_time_ns()-cp);wall[k].append(perf_counter_ns()-start)
    return dict(repetitions=reps,median_wall_ns={k:median(v)for k,v in wall.items()},
                median_cpu_ns={k:median(v)for k,v in cpu.items()},all_wall_ns=wall,all_cpu_ns=cpu)

@unittest.skipUnless(old.ROOT,'requires actual pinned HKB')
class TestStreamingSeal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old.TestMultiRootEnvelope.setUpClass();cls.t=old.TestMultiRootEnvelope()
    @classmethod
    def tearDownClass(cls):
        old.TestMultiRootEnvelope.tearDownClass()
    def build(self,w,qs,ls,p,result,sel,**kw):
        base=dict(expected_world=w,selections=sel,total_work_units=old.CAP,budget=old.FULL,envelope_budget=old.BIG);base.update(kw)
        return S.build_streaming_multi_root_envelope(self.t.b,w,p,qs,ls,result,**base)
    def verify(self,w,qs,ls,p,result,sel,o,**kw):
        base=dict(expected_world=w,selections=sel,total_work_units=old.CAP,budget=old.FULL,envelope_budget=old.BIG);base.update(kw)
        return S.verify_streaming_multi_root_envelope(self.t.b,w,p,qs,ls,result,o,**base)
    def exact_wire(self,o):
        # Independent actual legacy canonical byte stream, not just digest.
        p=M._payload(*args(o))
        raw=json.dumps(p,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode('utf8')
        count=sum(1 for _ in json.JSONEncoder(ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).iterencode(p))
        cap=old.BIG.max_payload_bytes
        rec=_RecordingDigest();m=M._Meter(old.CAP)
        with patch.object(S,'sha256',lambda:rec):
            h,n,stats=S._streaming_seal(*args(o),m,cap)
        self.assertEqual(bytes(rec.data),raw);self.assertEqual((h,n,m.work),(o.seal,o.sealed_payload_bytes,o.seal_work))
        self.assertEqual((stats.virtual_legacy_chunks,stats.digest_updates),(count,rec.calls))
        self.assertEqual(m.work,n+count);self.assertLessEqual(stats.max_buffer_bytes,S.CHUNK);self.assertLessEqual(stats.max_fragment_bytes,S.FRAGMENT_LIMIT)
        return stats
    def test_exact_fresh_actual_panel_and_seal_resources(self):
        cases=[('single',self.t.overlap(1,4)),('overlap2',self.t.overlap(2,5)),('overlap4',self.t.overlap(4,8)),
            ('overlap8',self.t.overlap(8,12)),('overlap16',self.t.overlap(16,16)),('overlap8_distinct_cues',self.t.overlap(8,12,False)),
            ('disjoint4',self.t.disjoint(4,4)),('disjoint8',self.t.disjoint(8,8)),('mixed_unknown_observed',self.t.mixed()),
            ('long_overlap2',self.t.overlap(2,140))]
        for label,(w,qs,ls,sel)in cases:
            a,p=self.t.solve(w,qs,ls);r=self.t.build(w,qs,ls,p,a.result,sel);self.assertIsNotNone(r.envelope,(label,r.reason));o=r.envelope
            z=self.build(w,qs,ls,p,a.result,sel);self.assertEqual(z,r,(label,z.reason))
            v=self.verify(w,qs,ls,p,a.result,sel,o);v1=self.t.verify(w,qs,ls,p,a.result,sel,z.envelope);self.assertEqual(v,v1);self.assertTrue(v.ok)
            stats=self.exact_wire(o)
            self.assertEqual(legacy(o),stream(o)[:3])
            # Measure only seal phase allocations/time on preexisting typed
            # envelope, independent byte capture above excluded.
            fs={'legacy':lambda:legacy(o),'stream':lambda:stream(o)}
            peaks={k:peak(fn)for k,fn in fs.items()}
            t=timing(fs)
            ROWS.append(dict(case=label,roots=len(qs),nodes=len(o.nodes),actual_fact_rows=len(o.facts),
                ordered_occurrences=sum(len(q.receipt_uses)for q in o.roots),payload_bytes=o.sealed_payload_bytes,
                same_exact_wire=True,same_typed_envelope=True,same_legacy_work=o.seal_work,same_build_work=r.work,same_verify_work=v.work,
                old_physical_digest_updates=stats.virtual_legacy_chunks,new_physical_digest_updates=stats.digest_updates,
                encoded_fragments=stats.encoded_fragments,max_digest_buffer=stats.max_buffer_bytes,max_fragment=stats.max_fragment_bytes,
                peak_traced_python_bytes=peaks,peak_median_bytes={k:median(v)for k,v in peaks.items()},**t))
    def test_exact_wire_unicode_escape_and_bounded_caps(self):
        h=self.t.h;w,qs,ls,sel=self.t.overlap(2,3)
        # Actual source fixture with long bounded Unicode/control-escaped
        # labels. Worst-case escaped row length independently measured.
        def long(x):return x+'γ\\"'+chr(1)*(240-len(x))
        en={x:long(x)for x in w.entities};roles={x:long(x)for x in w.schema}
        types={x:long(x)for x in set(w.entities.values())}
        scope=long(old.S);owner=long('owner')
        rw=h.Map({en[x]:types[t]for x,t in w.entities.items()},
            tuple(h.Role(roles[r.name],types[r.domain],types[r.target],r.functional)for r in w.roles),
            tuple(h.Fact(long(f.key),scope,en[f.subject],roles[f.role],en[f.obj],long(f.source))for f in w.facts))
        fit=((scope,rw.scope_versions[scope]),)
        sources=tuple(sorted({long(f.source)for f in w.facts}))
        rl=tuple(h.Law(long(l.key),tuple(roles[p]for p in l.path),roles[l.head],
                 None if l.guard is None else(roles[l.guard[0]],en[l.guard[1]]),sources,fit)for l in ls)
        rq=tuple(old.Query(en[q.subject],roles[q.predicate])for q in qs)
        rs=tuple(M.RootSelection(q,en[s.selected_object],s.input64)for q,s in zip(rq,sel,strict=True))
        p,_=caller_catalog_pin(self.t.b,rw,rl,owner=owner,context=scope)
        a=B.certified_multi_root_regular_read(self.t.b,rw,p,rq,rl,method='packed',total_work_units=old.CAP,budget=old.FULL)
        self.assertTrue(a.complete,a.reason)
        r=self.t.build(rw,rq,rl,p,a.result,rs);self.assertIsNotNone(r.envelope,r.reason);o=r.envelope
        z=self.build(rw,rq,rl,p,a.result,rs);self.assertEqual(z,r)
        st=self.exact_wire(o)
        # Exact byte and virtual-work caps succeed, lower fail atomically.
        self.assertEqual(stream(o,work=o.seal_work,cap=o.sealed_payload_bytes)[:3],legacy(o))
        for work,cap in ((o.seal_work-1,o.sealed_payload_bytes),(o.seal_work,o.sealed_payload_bytes-1),(0,o.sealed_payload_bytes),(o.seal_work,1)):
            m=M._Meter(work)
            with self.assertRaises((M._Cap,M._Refuse)):
                S._streaming_seal(*args(o),m,cap)
            self.assertLessEqual(m.work,work)
        self.assertEqual(self.build(rw,rq,rl,p,a.result,rs,total_work_units=r.work),r)
        self.assertIsNone(self.build(rw,rq,rl,p,a.result,rs,total_work_units=r.work-1).envelope)
        lim=replace(old.BIG,max_payload_bytes=o.sealed_payload_bytes)
        self.assertEqual(self.build(rw,rq,rl,p,a.result,rs,envelope_budget=lim),r)
        self.assertIsNone(self.build(rw,rq,rl,p,a.result,rs,envelope_budget=replace(lim,max_payload_bytes=o.sealed_payload_bytes-1)).envelope)
        self.assertTrue(self.verify(rw,rq,rl,p,a.result,rs,o).ok)
        ROWS.append(dict(control='actual_escaped_utf8_and_caps',payload_bytes=o.sealed_payload_bytes,
            max_fragment_bytes=st.max_fragment_bytes,max_buffer_bytes=st.max_buffer_bytes,
            exact_literal_wire=True,exact_work=o.seal_work,smaller_caps_refused=True,exact_caps_accepted=True))
    def test_current_replay_stale_foreign_tamper_no_partial(self):
        w,qs,ls,sel=self.t.mixed();a,p=self.t.solve(w,qs,ls);r=self.build(w,qs,ls,p,a.result,sel);o=r.envelope
        self.assertIsNotNone(o);v=self.verify(w,qs,ls,p,a.result,sel,o);self.assertTrue(v.ok)
        self.assertTrue(self.verify(w,qs,ls,p,a.result,sel,o,total_work_units=v.work).ok)
        self.assertFalse(self.verify(w,qs,ls,p,a.result,sel,o,total_work_units=v.work-1).ok)
        clone=self.t.h.Map.load(w.dump());self.assertEqual(clone.version,w.version)
        self.assertFalse(self.verify(clone,qs,ls,p,a.result,sel,o,expected_world=w).ok)
        moved=w.revise(add=(self.t.h.Fact('external','foreign','x0','edge','x1','source'),))
        self.assertFalse(self.verify(moved,qs,ls,p,a.result,sel,o).ok)
        changes=(replace(o,source_authenticated=True),replace(o,execution_permitted=0),replace(o,cues=(bytes(512),)),
                 replace(o,roots=(replace(o.roots[0],root_node=o.roots[1].root_node),*o.roots[1:])),
                 replace(o,roots=(replace(o.roots[0],receipt_uses=tuple(reversed(o.roots[0].receipt_uses))),*o.roots[1:])),
                 replace(o,roots=(replace(o.roots[0],alternatives=o.roots[0].alternatives[:-1]),*o.roots[1:])),
                 replace(o,facts=(replace(o.facts[0],source_group='external'),*o.facts[1:])),
                 replace(o,seal='0'*64))
        for z in changes:self.assertFalse(self.verify(w,qs,ls,p,a.result,sel,z).ok)
        # Actual larger envelope crosses digest buffer boundary. Inject
        # failure AFTER first real internal hash update but BEFORE entire
        # selected payload has been hashed; no partial authority.
        w,qs,ls,sel=self.t.overlap(8,12);a,p=self.t.solve(w,qs,ls)
        expected=self.t.build(w,qs,ls,p,a.result,sel).envelope
        self.assertGreater(expected.sealed_payload_bytes,S.CHUNK)
        original=S._Writer.flush;calls=[]
        def interrupted(x):
            n=len(x.buf);original(x);calls.append((x.updates,n))
            raise M._Cap('test_late_stream_failure')
        with patch.object(S._Writer,'flush',interrupted):
            bad=self.build(w,qs,ls,p,a.result,sel)
        self.assertEqual(len(calls),1);self.assertEqual(calls[0][0],1)
        self.assertGreater(calls[0][1],0);self.assertLess(calls[0][1],expected.sealed_payload_bytes)
        self.assertIsNone(bad.envelope);self.assertFalse(bad.execution_permitted or bad.write_permitted)
        self.assertEqual(bad.work,bad.verification_work+bad.index_work+bad.selected_export_work+bad.seal_work+bad.unreceipted_phase_grant)
        ROWS.append(dict(control='current_replay_atomic',exact_work=v.work,stale_foreign_refused=True,tampered_refusals=len(changes),
                         late_internal_hash_failure_no_partial=True,partial_internal_hash_bytes=calls[0][1],
                         full_expected_payload_bytes=expected.sealed_payload_bytes,no_authority=True))
    def test_actual_end_to_end_resources(self):
        for label,(w,qs,ls,sel)in [('single',self.t.overlap(1,4)),('overlap8',self.t.overlap(8,12)),('overlap16',self.t.overlap(16,16)),('disjoint8',self.t.disjoint(8,8))]:
            a,p=self.t.solve(w,qs,ls);r=self.t.build(w,qs,ls,p,a.result,sel);o=r.envelope
            funcs={'legacy_build':lambda:self.t.build(w,qs,ls,p,a.result,sel),'stream_build':lambda:self.build(w,qs,ls,p,a.result,sel),
                   'legacy_verify':lambda:self.t.verify(w,qs,ls,p,a.result,sel,o),'stream_verify':lambda:self.verify(w,qs,ls,p,a.result,sel,o)}
            self.assertEqual(funcs['legacy_build'](),funcs['stream_build']())
            self.assertEqual(funcs['legacy_verify'](),funcs['stream_verify']())
            peaks={k:peak(fn)for k,fn in funcs.items()}
            t=timing(funcs,reps=11)
            ROWS.append(dict(control='end_to_end',case=label,peak_traced_python_bytes=peaks,peak_median_bytes={k:median(v)for k,v in peaks.items()},**t))
if __name__=='__main__':
    assert not any(n.startswith(('ziwago','torch'))for n in sys.modules)
    s=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestStreamingSeal))
    assert not any(n.startswith(('ziwago','torch'))for n in sys.modules)
    if OUT:Path(OUT).write_text(json.dumps(dict(tests_run=s.testsRun,success=s.wasSuccessful(),skips=len(s.skipped),
        batch_source_sha=sha256(Path(B.__file__).read_bytes()).hexdigest(),rows=ROWS),indent=2)+'\n')
    sys.exit(0 if s.wasSuccessful() and not s.skipped else 1)
