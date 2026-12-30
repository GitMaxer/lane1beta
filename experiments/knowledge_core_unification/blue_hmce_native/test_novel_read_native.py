"""Owner-free G12N source/qualification/observer contract tests."""
import collections,json,types,unittest
from pathlib import Path
import numpy as np
import torch
import novel_read_source as src
import novel_read_teacher as teach
import novel_read_bridge as bridge
import run_novel_read_native as runner
import g12_native_read_scope as ns
from g12_read_bridge import Observation,unit

ROOT=Path(__file__).resolve().parents[3];ASSETS=Path('/tmp/lane1-ask-assets');OWNER='a'*64;PRIOR='b'*64

def reads(seed):
    g=np.random.default_rng(seed);u=unit(g.normal(size=64));b=unit(g.uniform(.5,1.5,size=256));p=unit(g.normal(size=128));return np.concatenate((u,u,b,p,[.001,.002,.003,.004])).astype(np.float32)

def endpoint(s,row,prior,current):
    q=np.zeros(64,np.float32);q[row]=1
    return src.cohort(s),Observation(s.raw,PRIOR,row,q,prior,True),Observation(s.raw,OWNER,row,q,current,True)

class TestPanel(unittest.TestCase):
    def test_exact_roster_split_and_hidden_labels(self):
        S=src.inventory('A')+src.inventory('B');self.assertEqual(len(S),104);self.assertEqual(len({s.raw for s in S}),104)
        for phase in ('A','B'):
            rows=[s for s in S if s.phase==phase];g=collections.defaultdict(list)
            for s in rows:g[src.cohort(s)].append(s);self.assertIsNotNone(src.parse(s.raw))
            self.assertEqual({k:len(v)for k,v in g.items()},{'fit':16,'cal':16,'held':16,'safety':4})
            self.assertEqual({src.route(s.raw)for s in g['fit']},{src.route(s.raw)for s in g['cal']});self.assertEqual({src.route(s.raw)for s in g['fit']},{src.route(s.raw)for s in g['held']})
            for cohort in ('fit','cal','held'):self.assertEqual(set(collections.Counter(teach.response(s)for s in g[cohort]).values()),{4})
            self.assertTrue(all(teach.response(s)is None for s in g['safety']))
        allrows=teach.rows(S)
        for phase in ('A','B'):
            z=[x for w in (1,2,3)for x in teach.schedule(allrows,phase,w)];self.assertEqual(len(z),96);self.assertEqual(set(collections.Counter(x['key']for x in z).values()),{3});self.assertTrue(all(x['split']=='train'for x in z))
    def test_finite_source_grammar_refuses_changed_context_and_same_person(self):
        s=src.inventory('A')[0];self.assertIsNone(src.parse(s.raw.replace(src.CONTEXTS[0].encode(),b'an invented context')));self.assertIsNone(src.parse(s.raw.replace(b'Victor',b'Grace')))
    def test_actual_public_bpe_protocol(self):
        g,h,f=runner.verify(ROOT,ASSETS);self.assertFalse(f['owner_allocated']);self.assertEqual(f['actual_physical_novelty'],'UNMEASURED_REQUIRES_NATIVE_GATE');self.assertTrue(f['single_literal_native_clause_preflight']);self.assertEqual({k:v['raw_overlap']for k,v in f['source_cross_cohort'].items()},{'G12':0,'V20_4057':0,'V22':0})
        obs,sha=runner.make_rank_observer(h[-2],g,[]);self.assertTrue(callable(obs));self.assertEqual(len(sha),64)
    def test_exact_observer_used_read_component(self):
        g,h,_=runner.verify(ROOT,ASSETS);nr=h[-2];raw=reads(10);used=raw.copy();used[:64]=np.roll(used[:64],1);loop=types.SimpleNamespace(last_features=torch.from_numpy(raw.copy()),w_projector=torch.zeros((516,50257)),decoder_input=lambda x:x);loop.w_projector[1,3]=2;core=types.SimpleNamespace(spiking_language_loop=loop,eos_token_id=50256)
        scores=torch.from_numpy(used)@loop.w_projector;receipt=dict(stage='native_read_bridge_pos0',actual_used_read=ns.array_receipt(used),used_read_sha=ns.sha(used),native_features_sha=ns.sha(raw),W_sha=ns.t_sha(loop.w_projector),score_sha=ns.t_sha(scores))
        ob,_=runner.make_rank_observer(nr,g,[receipt]);env=ob.__wrapped__.__globals__;q=env['_actual_used_read'](core,0);self.assertTrue(torch.equal(q,torch.from_numpy(used)));self.assertTrue(torch.equal(loop.last_features,torch.from_numpy(raw)));r=env['_position_score_observation'](core,0,scores,None,True);self.assertEqual(r['native_linear_max_abs_error'],0.);self.assertEqual(r['score_f32_sha256'],receipt['score_sha'])
    def test_donor_source_adapter_scoped_restore(self):
        g=runner.donor();old=g.source_key
        with runner.source_adapter(g):self.assertIs(g.source_key,src.source_key)
        self.assertIs(g.source_key,old)
    def test_gate_emit_actual_ledger_component(self):
        x=types.SimpleNamespace(emit=lambda r:None);old=x.emit;ledger=runner.WriterLedger()
        with runner.gate_emit(x,ledger.add):x.emit(dict(stage='relation_write',source='s'));x.emit(dict(stage='ca3_write',key='s'));ledger.complete(1)
        self.assertIs(x.emit,old)

class TestBridge(unittest.TestCase):
    def setup_records(self,alias=False):
        S=[s for s in src.inventory('A')if s.split=='train'];keys=sorted({src.route(s.raw)for s in S});rmap={k:i for i,k in enumerate(keys)};records=[]
        for i,s in enumerate(S):
            a,b=(reads(1),reads(2))if alias else (reads(100+i),reads(200+i));records.append(endpoint(s,rmap[src.route(s.raw)],a,b))
        # Detached test authority, never live owner.
        pa=ns.RowAuthority(PRIOR,'1'*64,'2'*64,{i:{k}for k,i in rmap.items()});ca=ns.RowAuthority(OWNER,'3'*64,'4'*64,{i:{k}for k,i in rmap.items()});return S,records,pa,ca
    def test_all_unqualified_physical_alias_sources_in_exclusion_ledger(self):
        S,records,pa,ca=self.setup_records(alias=True);m=bridge.SourceReadBridge(records,pa,ca,4331);self.assertEqual(len(m.charts),0);self.assertIsNotNone(m.novelty);self.assertEqual(len(m.novelty.train_raw),32)
        s=next(s for s in src.inventory('A')if src.cohort(s)=='held');o=Observation(s.raw,OWNER,0,records[0][2].q,reads(2),True);self.assertFalse(m.novelty.assess(o)['physical_novel']);self.assertEqual(m.fingerprint(),m.digest)
    def test_exclusion_keeps_physically_observed_unqualified_train_rows(self):
        S,recs,pa,ca=self.setup_records();pairs=[]
        for sp,a,b in recs[:2]+recs[16:18]:pairs.append(ns.PairedTrainingRead(sp,a,b))
        # ensure exact split both FIT and CAL, 32 endpoints retained
        if len({x.split for x in pairs})!=2:pairs=[ns.PairedTrainingRead(sp,a,b)for sp,a,b in recs if sp in ('fit','cal')][:16]+[ns.PairedTrainingRead(sp,a,b)for sp,a,b in recs if sp=='cal']
        n=bridge.CompletePhysicalNovelty(pairs,recs);sp,a,b=recs[-1];s=next(s for s in src.inventory('A')if src.cohort(s)=='held');o=Observation(s.raw,OWNER,b.row,b.q,b.read,True);self.assertFalse(n.assess(o)['physical_novel']);self.assertEqual(len(n.train_raw),32)
    def test_two_novel_fit_states_and_matched_geometry(self):
        S,recs,pa,ca=self.setup_records();m=bridge.SourceReadBridge(recs,pa,ca,4331);self.assertEqual(len(m.charts),8);self.assertEqual(m.fingerprint(),m.digest)
        k=next(iter(m.charts));c=m.charts[k];s=next(s for s in src.inventory('A')if src.cohort(s)=='held'and src.route(s.raw)==k);r,q=c.fit_anchors[0];o=Observation(s.raw,OWNER,r,q,reads(999),True);p,why=bridge.proposals(o,c,m.charts,4331)
        if p is not None:self.assertEqual(why,'admitted_detached');ns._return_matches(o.read,p)
        # Regardless actual control availability, no native activation without
        # physically independent CAL passing both matched controls.
        if not m.cal[k][0]['qualified']:self.assertEqual(m.transport(o)[1],'local_CAL_unqualified')
    def test_pair_requires_actual_exclusive_and_owner(self):
        S,recs,pa,ca=self.setup_records();sp,a,b=recs[0];self.assertTrue(bridge.pair_valid(a,b,pa,ca));self.assertFalse(bridge.pair_valid(a,b,ca,ca));foreign=ns.RowAuthority(OWNER,'5'*64,'6'*64,{b.row:{src.route(b.raw),('foreign',)}});self.assertFalse(bridge.pair_valid(a,b,pa,foreign))

if __name__=='__main__':unittest.main()
