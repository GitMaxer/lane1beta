"""Actual pinned Flat methods + independent cap with synthetic sensory/physics fixture, no real Flat owner."""
import contextlib, unittest
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from run_native_v11 import inventory, rn, direct_deliveries, v11_deliveries, SEED
from native_read_v11 import NativeReadScope,bpe_from_actual
from candidate_v10 import CandidateV10,Flags
from crossed_v7 import parse
from typed_filter import FilterScope
from salience_fixture_v9 import Fixture
from typed_geometry import sha,canon
REPO=Path(__file__).resolve().parents[3]
ASSETS=Path('/tmp/lane1-ask-assets')
torch,Flat,*_=rn.ar.source(REPO,ASSETS)
torch.set_num_threads(1)
class Readout:
    def __init__(self):
        self.w_ca3_attractors=torch.empty((0,64));self.w_ca3_salience=torch.empty(0)
        self.last_top_pole_idx=-1;self.last_ca3_no_match=True;self.last_top_pole_resonance=0.
    def _compute_cortical_sdr2048(self,t,normalize=False):
        x=torch.zeros(2048);x[torch.tensor([i%2048 for i in t],dtype=torch.long)]=1
        return x
    def clean_up_stimulus_in_ca3_attractor(self,q,q_sdr2048=None,**kw):return q,[]
class Life:
    def tick(self,owner,x):
        owner.chemistry.tick+=1;z=torch.zeros(4)
        return NS(zone_event_frames=(NS(tick_id=owner.chemistry.tick,active_zone_ids=(),zone_weights=z,spikes_by_zone=z,mesh_activity=z,mesh_winner_zones=z,mesh_final_source=z,router_input=x),))
class Mini:
    CONTENT_STOP=Flat.CONTENT_STOP;QUERY_PREPARATION_MODES=Flat.QUERY_PREPARATION_MODES
    clause_content_ids=Flat.clause_content_ids;compute_stimulus_vec64=Flat.compute_stimulus_vec64;ca3_sdr_address=Flat.ca3_sdr_address
    compute_clause_attractor_poles=Flat.compute_clause_attractor_poles;_prepare_language_query=Flat._prepare_language_query
    _language_concept_labels=Flat._language_concept_labels;_record_pole_telemetry_from_vectors=Flat._record_pole_telemetry_from_vectors
    def __init__(self,f):
        self.f=f;self._id_to_token_raw=f.rev;self.chemistry=NS(tick=0);self.life=Life()
        self.dendritic_plateau_readout=Readout();self.ca3_fragment_address=False;self.ca3_contrast_memory=None
        self.spiking_language_loop=NS(detail_pending=None);self.dialogue_state=NS(classify_utterance_domains=lambda q:[],is_identity_query=lambda q:False,identity_pole_vec=None,recent_pole_vectors=[])
        self.role_filler_binder=NS(extract_slot_bindings=lambda q:{},rewrite_utterance_to_canonical_for_ca3=lambda q,b:q)
    def encode_text(self,text):return list(self.f.tokenize(text.encode())[0])
    def decode_token(self,i):return bytes(self.f.tok._GPT2_BYTE_DECODER[c]for c in self._id_to_token_raw[i]).decode('utf-8','replace')
    def get_vec64(self,i):return torch.from_numpy(self.f.vector(i,self.decode_token(i).encode()).copy())
    def _transmit_temporal_vector(self,x):return x
    def _require_life(self):return self.life
    def _prepare_language_sequence(self,q,poles,**kw):return self.life.tick(self,q)
    def _language_token_components(self,*a,**kw):raise AssertionError('no generation fixture')
    def digest(self):return sha(canon({'fixture_tick':self.chemistry.tick,'fixture_owner':self.f.owner_sha}))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=Fixture(REPO,ASSETS/'data/gpt2',seed=SEED);cls.train,cls.rows=inventory()
    def read(self,s,flags=None,direct=False,corrupt=False):
        core=Mini(self.f);b=bpe_from_actual(core,s);q=core.compute_stimulus_vec64(list(b.token_ids));log=[]
        with contextlib.ExitStack()as stack:
            scope=None
            if flags is not None:
                c=CandidateV10(flags);self.assertTrue(c.enroll_v7(self.train,seed=SEED)['qualified'])
                scope=stack.enter_context(NativeReadScope(core,c,b,lambda c:c.digest(),self.f.provider_sha,log.append,fixture=True).scope())
            elif direct:stack.enter_context(FilterScope(core,s.raw,parse,'preserve',log.append).scope())
            with rn.cap.observe_source(core,'stock')as events:result=core._prepare_language_query(s.prompt,q)
            if scope:
                if corrupt:events[-1]['q']['sha256']='0'*64
                final=scope.finalize(events,tick_after=core.chemistry.tick,eventful=False)
        self.assertNotIn('_prepare_language_query',vars(core))
        return result,events,log,final if scope else None
    def test_exact_stock_default_sidecar(self):
        for r in self.rows[:2]:
            s=r['source'];a,e,_,_=self.read(s)
            for flags in (Flags(),Flags(sidecar=True)):
                b,g,log,fin=self.read(s,flags)
                self.assertTrue(torch.equal(a[0],b[0]));self.assertEqual(e,g);self.assertTrue(fin['cap_verified'])
    def test_g8_exact_parity_and_matching(self):
        s=self.rows[0]['source'];a,e,logs,_=self.read(s,direct=True)
        b,g,log,fin=self.read(s,Flags(filter=True,sidecar=True))
        self.assertEqual(e,g);self.assertEqual(direct_deliveries(logs),v11_deliveries(log))
        self.assertTrue(fin['cap_verified']);self.assertTrue(torch.equal(a[0],b[0]))
        _,_,sham,_=self.read(s,Flags(filter=True,filter_mode='sham'))
        p={r['point']:r for r in log if r['stage']=='v11_filter_plan'};h={r['point']:r for r in sham if r['stage']=='v11_filter_plan'}
        self.assertEqual(set(p),set(h));self.assertGreater(len(p),0)
        for k,r in p.items():self.assertEqual(len(r['actual_ids']),len(h[k]['actual_ids']))
    def test_unknown_exact_stock(self):
        for r in self.rows[-2:]:
            s=r['source'];a,e,_,_=self.read(s)
            b,g,log,fin=self.read(s,Flags(filter=True,sidecar=True,transport=True,weighting=True,address_provenance=True))
            self.assertEqual(e,g);self.assertTrue(torch.equal(a[0],b[0]));self.assertTrue(fin['cap_verified'])
            self.assertTrue(any(x.get('point')=='weighting'for x in log))
    def test_transport_before_actual_prep(self):
        s=self.rows[0]['source'];a,e,_,_=self.read(s)
        b,g,log,fin=self.read(s,Flags(transport=True,transport_angle=.25))
        self.assertTrue(torch.equal(b[0],b[1][0]))
        self.assertEqual(next(x for x in g if x['stage']=='preparation')['q'],g[-1]['q'])
        self.assertTrue(fin['cap_verified']);self.assertTrue(any(x['stage']=='v11_post_cleanup_transport'for x in log));self.assertFalse(torch.equal(a[0],b[0]))
    def test_cap_corruption_rejects(self):
        with self.assertRaises((ValueError,RuntimeError)):
            self.read(self.rows[0]['source'],Flags(filter=True),corrupt=True)
    def test_source_pins_inventory(self):
        from run_native_v11 import pins
        self.assertGreater(len(pins()),20);self.assertEqual(len(self.rows),10);self.assertEqual(len(self.train),48)
if __name__=='__main__':unittest.main()
