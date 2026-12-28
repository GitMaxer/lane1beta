"""Light deterministic verifier tests. Synthetic rows test rejection only;
checked-in ledger assertions use independently audited historical data.
No native runtime import or network.
"""
from copy import deepcopy
import gzip,hashlib,json,tempfile,unittest
from pathlib import Path
import audit

ROOT=Path(__file__).parent


def tiny_synthetic():
    h=audit.read_hash([0.0]*audit.WIDTH);tag='a'*64
    case={'key':'A-train-0-red','family':'A','split':'train','color':'red','target':1}
    ranks=[];dist=[];dec=[];prefix=[]
    for pos,token in enumerate((1,audit.EOS)):
        ranks.append(dict(position=pos,prefix=prefix.copy(),eventful=True,full_vocabulary_count=50257,feature_sha256=h,frame_ticks=[pos+1],physical_frame_ticks=[pos+1],tick_before=pos,tick_after=pos+1,winner=token,rank=1,worst_rank=1,margin=1.))
        dist.append(dict(position=pos,prefix=prefix.copy(),eventful=True,read={'sha':h,'values':[0.]*516},score_sha=tag,visible_frames=[{'tick':pos+1}],winner=token))
        dec.append(dict(position=pos,eventful=True,vocabulary=50257,selected=token,argmax=token,status='selected_by_search',raw_eos={'available':True,'eos_token_id':audit.EOS}))
        prefix.append(token)
    row=dict(case_id=case['key'],family='A',split='train',target=1,native_surface_verified=True,observed_receipt_sha256=tag,full_rank=ranks,raw_decisions=dec,distributions=dist,decision_count=2,physical_ticks=2,decision_ids=prefix,eventless_decisions=0,learned_eos=True,finish_reason='learned_eos',surface_ids=[1],exact_eos=True,first_correct=True,observed_output='red',content_exact=True)
    return dict(arm='control',label='test_only',case=case['key'],row=row),case


class VerifierTests(unittest.TestCase):
    def test_exact_framed_float_bits(self):
        self.assertEqual(audit.tensor_hash([0.]*64,64),'c139587a32b52c3071825dc1faa1c34aabc4f853c0c9b14891681b4686b76134')
        self.assertNotEqual(audit.tensor_hash([-0.]+[0.]*63,64),audit.tensor_hash([0.]*64,64))
        with self.assertRaises(ValueError):audit.read_hash([0.]*515)
        with self.assertRaises(ValueError):audit.read_hash([float('nan')]*516)
    def test_native_exact_label_derived(self):
        rec,case=tiny_synthetic();r=audit.validate_free(rec,case);self.assertTrue(r['exact']);self.assertEqual(r['calls'],2)
        rec['row']['exact_eos']=False
        with self.assertRaisesRegex(ValueError,'exact content'):audit.validate_free(rec,case)
    def test_read_hash_tamper(self):
        rec,case=tiny_synthetic();rec['row']['distributions'][0]['read']['values'][0]=1.
        with self.assertRaisesRegex(ValueError,'read SHA'):audit.validate_free(rec,case)
    def test_unavailable_not_success(self):
        rec,case=tiny_synthetic();r=rec['row'];r['full_rank']=r['full_rank'][:1];r['distributions']=r['distributions'][:1];r['raw_decisions']=r['raw_decisions'][:1]
        r['full_rank'][0].update(eventful=False,margin=None,rank=None,worst_rank=None,winner=None)
        r['distributions'][0].update(eventful=False,winner=None)
        r['raw_decisions'][0].update(eventful=False,selected=None,status='no_mesh_event',raw_eos={'available':False})
        r.update(decision_count=1,physical_ticks=1,decision_ids=[],eventless_decisions=1,learned_eos=False,finish_reason='no_mesh_event',surface_ids=[],exact_eos=False,first_correct=False,observed_output='',content_exact=False)
        a=audit.validate_free(rec,case);self.assertFalse(a['available']);self.assertFalse(a['exact']);self.assertFalse(a['all_eventful'])
        r['exact_eos']=True
        with self.assertRaises(ValueError):audit.validate_free(rec,case)
    def test_full_vocab_and_clock_guards(self):
        r,c=tiny_synthetic();r['row']['raw_decisions'][0]['vocabulary']=5
        with self.assertRaisesRegex(ValueError,'vocab'):audit.validate_free(r,c)
        r,c=tiny_synthetic();r['row']['full_rank'][0]['physical_frame_ticks']=[2]
        with self.assertRaisesRegex(ValueError,'physical frame'):audit.validate_free(r,c)
    def test_pair_interaction_not_marginal_only(self):
        a=audit.interaction([True,False,False,True]);b=audit.interaction([False,True,True,False]);self.assertEqual(a['interaction'],2);self.assertEqual(b['interaction'],-2)
        self.assertEqual(a['interaction']+b['interaction'],0)
        with self.assertRaises(ValueError):audit.interaction([True,False,1,True])
    def test_blob_exact_manifest_rejects_mutation(self):
        raw=b'abc';m={'kind':'phase','commit':audit.PHASE,'path':'tools/probes/ca3_fix/results/tdr-phase-factorial/x.txt','rel':'x.txt','size':3,'sha256':hashlib.sha256(raw).hexdigest(),'git_blob_sha':hashlib.sha1(b'blob 3\0'+raw).hexdigest()}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'phase';p.mkdir();(p/'x.txt').write_bytes(raw);self.assertEqual(audit.verify_inputs(Path(d),[m])['pinned_blobs'],1)
            (p/'x.txt').write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError,'SHA256'):audit.verify_inputs(Path(d),[m])
    def test_group_denominators_not_conditioned_on_correctness(self):
        r,c=tiny_synthetic();a=audit.validate_free(r,c);b=dict(a,case='A-heldout-0-red',split='heldout',available=False,all_eventful=False,exact=False)
        x=audit.counts([a,b])['A'];self.assertEqual((x['n'],x['exact'],x['available'],x['heldout']['n'],x['heldout']['available']),(2,1,1,1,0))


class AuditedLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary=json.loads((ROOT/'summary.json').read_text());raw=gzip.decompress((ROOT/'ledger.json.gz').read_bytes());cls.ledger=json.loads(raw);cls.manifest=json.loads((ROOT/'source_manifest.json').read_text());cls.raw=raw
    def test_checked_in_artifact_exact(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(),self.summary['ledger_raw_sha256']);self.assertEqual(hashlib.sha256((ROOT/'ledger.json.gz').read_bytes()).hexdigest(),self.summary['ledger_gzip_sha256']);self.assertEqual(hashlib.sha256((ROOT/'source_manifest.json').read_bytes()).hexdigest(),self.summary['manifest_sha256']);self.assertEqual(len(self.manifest),94)
    def test_authentic_denom_and_gate(self):
        d=self.ledger;self.assertEqual(d['phase_totals']['free'],688);self.assertEqual(d['prior_totals']['free'],1072);self.assertEqual(d['phase_totals']['rehashed_reads']+d['prior_totals']['rehashed_reads'],3618);self.assertEqual(d['phase_totals']['cue_source_vector_rehashes']+d['prior_totals']['cue_source_vector_rehashes'],14080);self.assertEqual(d['phase']['1901']['gate']['A_exact'],4);self.assertFalse(d['phase']['1901']['gate']['passed']);self.assertEqual(d['prior']['fresh']['gate']['A_exact'],7);self.assertFalse(d['prior']['fresh']['gate']['passed'])
    def test_real_factorial_cue_polarity_and_history(self):
        d=self.ledger;self.assertEqual([x['B']['exact'] for x in d['factorial']['1883']['360']['cell_counts']],[4,3,5,8]);self.assertEqual([x['B']['exact'] for x in d['factorial']['1885']['360']['cell_counts']],[6,3,6,4]);e=d['factorial']['1883']['360']['paired_effects']['B']['read_off_given_train_on'];self.assertEqual((e['positive'],e['negative'],e['sum']),(2,3,-1));self.assertEqual([d['history'][k]['raw_equal'] for k in ('1883','1885','anchor')],[160,160,112])
    def test_real_route_non_conflicts_and_negative_interaction(self):
        d=self.ledger['route_source'];self.assertEqual(len(d['conflict_decisions']),6)
        self.assertEqual([(d[k]['calls'],d[k]['omitted'],d[k]['case_exact_raw_equal']) for k in ('anchor','conflict-cue-off','anchor-conflict-cue-off')],[(32,0,13),(32,6,13),(32,6,13)])
        r=next(r for r in d['per_case'] if r['case']=='A-heldout-1-white');self.assertEqual([c['exact'] for c in r['cells']],[False,True,False,False]);self.assertEqual(r['effects']['interaction'],-1)
    def test_prior_source_cue_isolation_and_gain_denominator(self):
        p=self.ledger['prior'];self.assertEqual(sum(p[s]['cue_isolation']['raw_equal'] for s in ('1883','1885')),96)
        self.assertTrue(all(not v['whole_owner_digest_equal'] for s in ('1883','1885') for v in p[s]['cue_isolation']['endpoint'].values()))
        gain=p['gain']['interventions'];self.assertAlmostEqual(gain['syntax-gain']['mean_final_train_plus_free_gain'],.0333025559916028);self.assertAlmostEqual(gain['readout-gain']['mean_final_train_plus_free_gain'],.769622802229251)


if __name__=='__main__':unittest.main()
