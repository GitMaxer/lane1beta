"""No native owner: exact archived V17e actual source/physical teacher replay + reverse gates."""
import argparse,collections,copy,gzip,hashlib,json,sys,unittest
from pathlib import Path
from run_reverse_stock_v17g import RD,ENG,FIXED,build_panel,fixed_B_extended,fixed_A_reverse,fixed_B,B_checkpoint,reverse_transition
from salience_fixture_v9 import Fixture
from audit_reverse_stock_v17g import distinct_wave,inspect_training,verify_wave,panel_read,BA_stats
ROOT=RD.parents[2];ASSETS=None
class T(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.panel=build_panel(Fixture(ROOT,ASSETS/'data/gpt2',seed=FIXED).tokenize);r=json.loads((ENG/'results_v17/source_registry.json').read_text());cls.source={x['source_sha']:x for x in r['sources']};cls.targets={k:dict(tokens=list(x.tokens),text=x.text)for k,x in cls.panel.targets.items()}
 def test_exact_reverse_schedule(self):
  p=self.panel;B=sum((fixed_B_extended(p,w)for w in range(1,7)),());A=sum((fixed_A_reverse(p,w)for w in (1,2,3)),());self.assertEqual(len(B),192);self.assertEqual(len(A),96);self.assertEqual(set(collections.Counter(B).values()),{12});self.assertEqual(set(collections.Counter(A).values()),{6});self.assertEqual(set(B),set(p.Btrain));self.assertEqual(set(A),set(p.groups['A_train']));self.assertEqual(B[:96],sum((fixed_B(p,w)for w in (1,2,3)),()));self.assertFalse(set(B)&set(p.Bheld))
 def test_strict_gate_and_independent_reverse_metric(self):
  p=self.panel;B=p.Btrain+p.Bheld;A=p.A
  def row(k,exact,eventful=True):
   t=list(p.targets[k].tokens);win=t[0]if exact else(t[0]+1)%50256;return dict(source_instance_sha=k,category=p.sources[k].category,exact=exact,expected=t,ranks=[dict(eventful=eventful,winner=win)],actual=dict(decision_ids=t if exact else([win]if eventful else[]),learned_eos=exact))
  old={k:row(k,False,i!=0)for i,k in enumerate(B)};full={k:row(k,True)for k in B};partial=dict(full);partial[B[-1]]=row(B[-1],False);self.assertTrue(B_checkpoint(p,old,full)['strict_current_B48']);self.assertFalse(B_checkpoint(p,old,partial)['strict_current_B48']);self.assertFalse(B_checkpoint(p,full,full)['strict_current_B48']);a0={k:row(k,False,i!=0)for i,k in enumerate(A)};a1={k:row(k,i<12)for i,k in enumerate(A)}
  with self.assertRaises((ValueError,RuntimeError)):reverse_transition(p,partial,partial,a0,a1)
  with self.assertRaises((ValueError,RuntimeError)):reverse_transition(p,full,{k:full[k]for k in B[:-1]},a0,a1)
  r=reverse_transition(p,full,partial,a0,a1);self.assertEqual(r['B']['retained'],47);self.assertEqual(r['A']['strict_new'],11);self.assertEqual(r['A']['unavailable_to_exact'],1);self.assertEqual(r['A']['post_exact'],12)
  def aud(d):return {k:dict(source=k,category=z['category'],expected=z['expected'],exact=z['exact'],eventful_first=z['ranks'][0]['eventful'],first=z['ranks'][0]['winner']if z['ranks'][0]['eventful']else None,natural_eos=z['actual']['learned_eos'],decisions=z['actual']['decision_ids'])for k,z in d.items()}
  self.assertEqual(r,BA_stats(B,A,aud(full),aud(partial),aud(a0),aud(a1)))
 def test_actual_archived_ordinary_wave_and_full_panels(self):
  p=ENG/'results_v17e_actual/3719-A288.jsonl.gz';self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'c5b23898135fe1bb196bc84e69289bbee35ca3530c863a2bb8127f01b7acc8a6');A=self.panel.groups['A_train'];schedule=tuple(A[(i+3+5*j)%16]for j in range(2)for i in range(16));waves=collections.defaultdict(distinct_wave);q=None;panel_rows=[];badsource=None
  with gzip.open(p,'rt')as f:
   for l in f:
    x=json.loads(l)
    if q is None and x['stage']=='v17d_A_wave_terminal':q=verify_wave(x,waves,self.source,{1:schedule});continue
    if q is None:
     if x['stage']=='v17_source_begin'and badsource is None:badsource=copy.deepcopy(x)
     inspect_training(x,waves,self.source,self.targets,{1:schedule})
    elif x['stage']=='v17_actual_free'and x['tag']=='A192':
     panel_rows.append(x)
     r=panel_read(x,self.source[x['source_instance_sha']],self.targets[x['source_instance_sha']],keep_reads=x['category']=='A_train');self.assertTrue(r['exact'])
     if len(panel_rows)==24:break
  self.assertEqual(q['actual_token_cap_joins'],256);self.assertEqual(q['source_writers'],32);self.assertEqual(len(panel_rows),24)
  bad=copy.deepcopy(panel_rows[0]);bad['ranks'][0]['score_f32_sha256']='0'*64
  with self.assertRaises((RuntimeError,ValueError)):panel_read(bad,self.source[bad['source_instance_sha']],self.targets[bad['source_instance_sha']])
  badsource['raw_bpe_ids'][0]+=1
  with self.assertRaises((RuntimeError,ValueError)):inspect_training(badsource,collections.defaultdict(distinct_wave),self.source,self.targets,{1:schedule})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();ASSETS=a.assets;unittest.main(argv=[sys.argv[0]])
