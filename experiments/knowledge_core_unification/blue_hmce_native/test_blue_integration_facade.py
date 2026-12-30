"""Owner-free BLUE facade tests. No actual Flat/MoE owner or training."""
import builtins,contextlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import blue_integration_facade as b

BLUE=Path(__file__).resolve().parents[3];ASSETS=Path('/tmp/lane1-ask-assets')

class EvidenceTests(unittest.TestCase):
    def test_default_off_does_not_import_runtime(self):
        old=builtins.__import__
        def guard(name,*a,**kw):
            if name in ('torch','native_hmce_core_v23','cell_atlas_v28','local_identity_geometry_v29'):raise AssertionError('disabled default imported alternate runtime')
            return old(name,*a,**kw)
        with patch('builtins.__import__',guard):
            with b.BlueFacade()as f:
                x=f.state();self.assertIsNone(x['native']);self.assertIsNone(x['property']);self.assertIsNone(x['evidence']);self.assertFalse(x['release_permitted'])
                with self.assertRaises(RuntimeError):
                    with f.read('anything'):pass
    def test_exact_published_evidence_keeps_raw_failure(self):
        e=b.Evidence();x=e.claim();self.assertEqual(x['actual_g11_two_cohort']['source_complete'],12);self.assertEqual(x['actual_g11_two_cohort']['common_sham_complete'],9);self.assertEqual(x['actual_v23']['raw_changed_leaves'],8);self.assertFalse(x['actual_v23']['raw_strict_parity']);self.assertFalse(x['actual_v23']['raw_strict_parity_waived']);self.assertTrue(x['actual_v23']['actual_source_score_receipts_equal']);self.assertFalse(x['identity']['v29_held_strict_gain']);self.assertEqual(x['v22_mirror']['source_strict_acquired'],64);self.assertEqual(x['v22_mirror']['common_sham_strict_acquired'],36);self.assertEqual(x['v22_mirror']['held_selected_q_row_read_score_alias_to_same_key'],24);self.assertFalse(x['v22_mirror']['independent_seed_replication']);self.assertFalse(x['v20']['strict_held_acquisition_gate']);self.assertEqual(x['v20']['factorized_adaptive'],[18,6]);self.assertEqual(x['v20']['factorized_deranged'],[21,9]);self.assertFalse(x['release_permitted'])
    def test_tampered_matrix_refused(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'fake.json';x=json.loads(b.MATRIX.read_bytes());x['release_permitted']=True;p.write_text(json.dumps(x))
            with patch.object(b,'MATRIX',p):
                with self.assertRaises(RuntimeError):b.Evidence()
    def test_all_speculative_native_modes_refused(self):
        for mode in ('stock','g11_source_cue','factorized_fixed','factorized_adaptive','common_cue_sham','v29','property_bridge','route_provenance_hybrid','width_512','gpu','release'):
            with self.assertRaises(RuntimeError):b.Policy(native_mode=mode,research_ack=b.ACK)
        with self.assertRaises(RuntimeError):b.Policy(native_mode=b.NATIVE_MODE)
        with self.assertRaises(RuntimeError):b.Policy(property_mode='native')
        with self.assertRaises(RuntimeError):b.Policy(identity_diagnostic=True)
        self.assertEqual(b.Policy(native_mode=b.NATIVE_MODE,research_ack=b.ACK).native_mode,b.NATIVE_MODE)

class PropertyTests(unittest.TestCase):
    def setUp(self):
        from run_bridge_lifecycle_v21 import registry
        from run_expandable_property_chart_v25 import panel
        self.reg=registry();self.panel=panel;self.f=b.BlueFacade(b.Policy(property_mode=b.PROPERTY_MODE),property_registry=self.reg)
    def tearDown(self):self.f.close()
    def test_real_v25_v28_detached_state_observed_only(self):
        old=self.f.state()['property']['state_sha'];t,h=self.panel(self.reg,0);rec=self.f.observe_properties(t,0);self.assertNotEqual(old,rec['state_sha']);self.assertEqual(rec['native_updates'],0);self.assertIsNone(self.f.state()['native']);self.assertFalse(self.f.state()['property_native_applied'])
        observed=self.f.observed_properties(t[0].source_id);self.assertEqual(observed['source_sha'],t[0].digest);self.assertEqual(observed['authority'],'literal_raw_observed_fields_only');self.assertEqual(len(observed['measurements']),2);self.assertIsNone(observed['native_cue']);self.assertTrue(all('mass'in p and 'labels'in p and 'spans'in p for p in observed['measurements']))
        with self.assertRaises(RuntimeError):self.f.observed_properties(h[0].source_id)
        t1,h1=self.panel(self.reg,1);rec=self.f.observe_properties(t1,1);before=self.f.state();d=self.f.diagnose_properties(h1);self.assertEqual(before,self.f.state());self.assertIsNone(d['native_cue']);self.assertFalse(d['native_vector_used']);self.assertFalse(d['inferred_counterpart_in_native_cue']);self.assertEqual(d['metrics']['kind:A_to_B']['adaptive']['correct'],16);self.assertNotIn('rows',d['metrics']['kind:A_to_B']['adaptive'])
    def test_atomic_wrong_window_and_held_refusal(self):
        t,h=self.panel(self.reg,0);before=self.f.state()
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):self.f.observe_properties(h,0)
        self.assertEqual(before,self.f.state());self.f.observe_properties(t,0);after=self.f.state()
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):self.f.observe_properties(t,0)
        self.assertEqual(after,self.f.state())
    def test_separate_instances_and_live_scope_guard(self):
        with b.BlueFacade(b.Policy(property_mode=b.PROPERTY_MODE),property_registry=self.reg)as other:
            x=other.state()['property']['state_sha'];t,h=self.panel(self.reg,0);self.f.observe_properties(t,0);self.assertEqual(other.state()['property']['state_sha'],x);self.assertNotEqual(self.f.state()['property']['state_sha'],x)
        prev=self.f.state();self.f._active=True
        try:
            with self.assertRaises(RuntimeError):self.f.diagnose_properties(h)
            with self.assertRaises(RuntimeError):self.f.observe_properties(t,1)
        finally:self.f._active=False
        self.assertEqual(prev,self.f.state())

    def test_scope_delegation_separate_state_fixture_no_owner(self):
        # Synthetic facade orchestration fixture only. V23's real native
        # lease and source scopes are tested by its own exact donor tests;
        # this case checks the wrapper does not add property/teacher inputs.
        class FixtureKernel:
            def __init__(self):self.calls=[];self.core=object();self.closed=False
            @contextlib.contextmanager
            def train(self,ids):self.calls.append(('train',ids));yield self.core
            @contextlib.contextmanager
            def read(self,s):self.calls.append(('read',s));yield self.core
            def state(self):return {'synthetic_fixture':True}
            def close(self):self.closed=True
        with b.BlueFacade(b.Policy(native_mode=b.NATIVE_MODE,research_ack=b.ACK,property_mode=b.PROPERTY_MODE),property_registry=self.reg)as f:
            t,h=self.panel(self.reg,0);f.observe_properties(t,0);old=f.state()['property'];k=FixtureKernel();f._kernel=f._kernel_ref=k
            with f.train(('literal-train-1','literal-train-2'))as core:
                self.assertIs(core,k.core)
                with self.assertRaises(RuntimeError):f.diagnose_properties(h)
            with f.read('literal-held-1')as core:self.assertIs(core,k.core)
            self.assertEqual(k.calls,[('train',('literal-train-1','literal-train-2')),('read','literal-held-1')]);self.assertEqual(f.state()['property'],old)
        self.assertTrue(k.closed)

class NativeAdmissionTests(unittest.TestCase):
    def test_actual_shape_gate_component(self):
        import torch
        w=torch.zeros((516,50257),dtype=torch.float32);l=types.SimpleNamespace(w_projector=w,d_features=516,architecture_id='mesh-coincidence-v1-64x2-history',decoder_axis=None,token_ids=list(range(50257)),token_to_col={i:i for i in range(50257)});m=types.SimpleNamespace(n_columns=4,neurons_per_column=256,n_in=64);core=types.SimpleNamespace(moe_cortex=m,spiking_language_loop=l,eos_token_id=50256)
        self.assertEqual(b.native_profile(core),b.Evidence().data()['native_profile']);m.neurons_per_column=512
        with self.assertRaises(RuntimeError):b.native_profile(core)
        m.neurons_per_column=256;l.decoder_axis=torch.ones(516)
        with self.assertRaises(RuntimeError):b.native_profile(core)
        l.decoder_axis=None;l.token_ids=l.token_ids[:-1]
        with self.assertRaises(RuntimeError):b.native_profile(core)
    def test_supplied_virtual_identity_slots_no_axis_or_native_vector(self):
        i=b.IdentityDiagnostics(('Victor','Grace','Nora'),b.Evidence());s=i.state();g=i.describe('Grace');self.assertEqual(g['slot'],0);self.assertTrue(g['anchor_sha']);self.assertFalse(g['learned_identity']);self.assertFalse(i.describe('Foreign')['native_transport']);self.assertIsNone(i.describe('Foreign')['slot']);self.assertEqual(i.state(),s);self.assertFalse(hasattr(i,'transport'));self.assertFalse(hasattr(i,'fit'))
    def test_real_v23_owner_free_roster_and_foreign_core_refusal(self):
        import native_hmce_core_v23 as v23
        r=v23.PinnedNative(BLUE,ASSETS)
        try:
            S=r.g11.Source;raw=b'Dawn file: Grace sent a parcel to Victor. Give the sender badge.';s=S('train',0,raw,'train','B',0);p=v23.Policy(enabled=True,source_mode='source_cue',experimental=False,capacity=32);inv=v23.SourceInventory((s,),r,p);self.assertEqual(inv.keys['train'],('observed_badge_role','sender','Grace'))
            # Native SourceInventory cannot accept a property diagnostic or
            # inferred counterpart object as source authority.
            with self.assertRaises(RuntimeError):v23.SourceInventory(({'source_id':'train','inferred':'metal'},),r,p)
            with b.BlueFacade(b.Policy(native_mode=b.NATIVE_MODE,research_ack=b.ACK))as f:
                with self.assertRaises(RuntimeError):f.bind_native(r,types.SimpleNamespace(),(s,),emit=lambda x:None)
                self.assertIsNone(r._kernel_lease);self.assertIsNone(f.state()['native']);self.assertFalse(f.state()['release_permitted'])
        finally:r.close()

if __name__=='__main__':unittest.main()
