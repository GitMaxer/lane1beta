"""Component tests: actual pinned native methods on isolated tiny banks, no owner."""
import collections,types,unittest
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from g12_source_panel import inventory,parse,key,teacher,deranged_routes,category
from g12_precleanup_admission import Admission,compile_clause,MERGE

def basis(i):
    z=torch.zeros(64,dtype=torch.float32);z[i]=1;return z

class FakeCore:
    CONTENT_STOP=set()
    def __init__(self):
        self.ro=types.SimpleNamespace(w_ca3_attractors=torch.stack([basis(0)]),w_ca3_sdr=torch.zeros((1,2048)),w_ca3_salience=torch.ones(1),sdr_column_usage=torch.ones(2048),last_top_pole_idx=0,last_top_pole_resonance=.5,last_ca3_no_match=False,last_consolidated_boost_applied=False)
        self.dendritic_plateau_readout=self.ro
        self.ro._compute_cortical_sdr2048=lambda *a,**kw:torch.zeros(2048)
        self.ro.clean_up_stimulus_in_ca3_attractor=lambda v,*a,**kw:ReadoutMath.clean_up_stimulus_in_ca3_attractor(self.ro,v,*a,**kw)
        self.role_filler_binder=types.SimpleNamespace(extract_slot_bindings=lambda *a:{},rewrite_utterance_to_canonical_for_ca3=lambda s,*a:s)
        self.dialogue_state=types.SimpleNamespace(classify_utterance_domains=lambda *a:['fixture'],is_identity_query=lambda *a:False,identity_pole_vec=None,recent_pole_vectors=[])
        self.query=(.9*basis(0)+(.19**.5)*basis(1));self.stim_calls=0
    def encode_text(self,s):return [1,2,3]
    def clause_content_ids(self,ids):return list(ids)
    def compute_stimulus_vec64(self,ids):self.stim_calls+=1;return self.query.clone()
    def decode_token(self,t):return 'word'
    def ca3_sdr_address(self,*x):return [1,2,3]
    def _record_pole_telemetry_from_vectors(self,*a):return Flat._record_pole_telemetry_from_vectors(self,*a)

class FakeGate:
    def __init__(self,src,rows=None):
        self.core=FakeCore();self.ro=self.core.ro;self.sources={src.source_id:src};self.active=(src,key(src),(1,2,3));self.batch=(src.source_id,);self.rows=rows if rows is not None else[{('other',)}];self.capacity=128
    def check(self):assert self.ro is self.core.dendritic_plateau_readout

class Tests(unittest.TestCase):
    def setUp(self):self.src=inventory('A')[0];self.g=FakeGate(self.src);self.log=[];self.a=Admission(self.g,self.log.append,True)
    def original(self):return Flat.compute_clause_attractor_poles(self.g.core,self.src.prompt)
    def clone(self):
        fn,hash=compile_clause(Flat,self.a.decide);return fn(self.g.core,self.src.prompt)
    def test_exact_native_clone_noop(self):
        c=self.g.core;f,h=compile_clause(Flat,lambda *a:None);a=self.original();i=list(c.last_selected_ca3_pole_indices);r=list(c.last_selected_ca3_pole_resonances);n=c.stim_calls;c.stim_calls=0;b=f(c,self.src.prompt)
        self.assertTrue(torch.equal(a[0],b[0]));self.assertEqual(i,c.last_selected_ca3_pole_indices);self.assertEqual(r,c.last_selected_ca3_pole_resonances);self.assertEqual(n,c.stim_calls)
    def test_actual_cleanup_new_input(self):
        c=self.g.core;self.a.begin();b=self.clone();self.assertTrue(torch.equal(b[0],torch.nn.functional.normalize(c.query,dim=0)));self.assertEqual(c.last_selected_ca3_pole_indices,[-1]);self.assertEqual(c.last_selected_ca3_pole_resonances,[0.]);self.assertEqual(c.ro.last_top_pole_idx,0);self.assertEqual(c.stim_calls,1);self.a.finish(self.src,(b[0],b,None),c);self.assertIsNone(self.a.accepted);self.assertEqual([x['stage']for x in self.log],['g12_admission','g12_admission_selected'])
    def test_close_existing_route_refuses(self):
        self.g.rows=[{key(self.src)}];self.g.core.query=basis(0);b=self.clone();self.assertTrue(torch.equal(b[0],basis(0)));self.assertIsNone(self.a.accepted);self.assertEqual(self.log[-1]['reason'],'qualified_matching_route')
    def test_close_foreign_route_refuses(self):
        self.g.core.query=basis(0);self.clone();self.assertIsNone(self.a.accepted);self.assertEqual(self.log[-1]['reason'],'not_distinct_from_actual_native_bank')
    def test_real_native_writer_appends_qualified_new_q(self):
        from ziwago.cognition.language.parts.banks import ReadoutBanks
        c=self.g.core;self.a.begin();b=self.clone();v=b[0]
        old=c.ro.w_ca3_attractors[0].clone()
        row=ReadoutBanks._imprint_ca3_pole(c.ro,v,[1,2,3],[999],1.)
        self.assertEqual(row,1);self.assertEqual(len(c.ro.w_ca3_attractors),2)
        self.assertTrue(torch.equal(c.ro.w_ca3_attractors[0],old));self.assertTrue(torch.equal(c.ro.w_ca3_attractors[1],v))
        self.a.finish(self.src,(v,b,None),c)
    def test_read_only_no_injection(self):
        self.g.batch=None;b=self.clone();self.assertTrue(torch.equal(b[0],basis(0)));self.assertEqual(self.log[-1]['reason'],'read_only_or_unknown_route')
    def test_empty_bank_native_fallback(self):
        c=self.g.core;c.ro.w_ca3_attractors=torch.empty((0,64));c.ro.w_ca3_sdr=torch.empty((0,2048));c.ro.w_ca3_salience=torch.empty(0);self.g.rows=[];b=self.clone();self.assertTrue(torch.equal(b[0],torch.nn.functional.normalize(c.query,dim=0)));self.assertEqual(c.stim_calls,2);self.assertIsNone(self.a.accepted);self.assertEqual(self.log[-1]['reason'],'no_positive_native_cleanup')
    def test_source_mixture_and_hidden_teacher(self):
        ss=inventory('A')+inventory('B');self.assertEqual(len(ss),72);self.assertEqual(len({s.raw for s in ss}),72);sh=deranged_routes(ss)
        for phase in ('A','B'):
            tr=[s for s in ss if s.phase==phase and s.split=='train'];keys=collections.Counter(key(s)for s in tr);self.assertEqual(set(keys.values()),{2});self.assertEqual(collections.Counter(sh[s.source_id]for s in tr),keys)
            for k in keys:
                x=[s for s in tr if key(s)==k];self.assertNotEqual(sh[x[0].source_id],sh[x[1].source_id])
            for s in ss:
                if s.phase!=phase:continue
                if category(s)=='unknown_ref':self.assertIsNone(teacher(s));self.assertIsNone(sh[s.source_id])
                else:self.assertNotIn(teacher(s).encode(),s.raw)
if __name__=='__main__':unittest.main()
