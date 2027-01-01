import array,base64,copy,functools,hashlib,json,os,sys,unittest
from pathlib import Path
from panel import BPE,build,validate,sha,EOS,VOCAB_SIZE
from qualify import classify,examine,assess_stage,PASS_POS,PASS_NEG
from stage_io import export_free,export_teacher,FREE_KEYS
ROOT=Path(__file__).parent
REPO=os.environ.get('P87_REPO');ASSETS=os.environ.get('P87_ASSETS')

@functools.lru_cache(maxsize=256)
def score(winner):
 a=array.array('f',[-1])*VOCAB_SIZE;a[winner]=2
 if sys.byteorder!='little':a.byteswap()
 raw=a.tobytes();return base64.b64encode(raw).decode(),hashlib.sha256(raw).hexdigest()

def receipt(f, emitted, terminal='EOS', checkpoint=None):
 ds=[];prefix=[];tick=100
 for winner in emitted:
  b64,digest=score(winner) if winner is not None else (None,None)
  ds.append(dict(position=len(ds),prefix=prefix.copy(),eventful=winner is not None,tick_before=tick,tick_after=tick+2,physical_ticks=[tick+1,tick+2],score_f32_sha256=digest,score_f32_b64=b64,selected=winner));tick+=2
  if winner is not None:prefix.append(winner)
 checkpoint=checkpoint or ('1' if f['stage']=='pre_B' else '2')*64
 return dict(case=f['case'],owner=f['owner'],stage=f['stage'],prompt_ids=f['prompt_ids'].copy(),checkpoint_sha=checkpoint,restored_sha=checkpoint,target_input=False,decisions=ds,terminal=terminal)

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  if not REPO or not ASSETS:raise RuntimeError('P87_REPO/P87_ASSETS required; no skipped native BPE validation')
  cls.bpe=BPE(REPO,ASSETS);cls.panel=build(cls.bpe);cls.f={x['case']:x for x in cls.panel['free']};cls.o={x['case']:x for x in cls.panel['oracle']}
  cls.pos=next(x for x in cls.panel['oracle'] if x['expected'] is not None and len(x['expected'])>=4);cls.fp=cls.f[cls.pos['case']]
  cls.neg=next(x for x in cls.panel['oracle'] if x['kind']=='unknown_conjunction');cls.fn=cls.f[cls.neg['case']]
 def test_01_exact_regeneration(self):
  for k,v in self.panel.items():self.assertEqual(v,json.loads((ROOT/f'{k}.json').read_text()))
  self.assertEqual(sha(self.panel),json.loads((ROOT/'CORPUS_SUMMARY.json').read_text())['panel_sha256'])
 def reject_panel(self,fn):
  p=copy.deepcopy(self.panel);fn(p)
  with self.assertRaises((ValueError,KeyError)):validate(p,self.bpe)
 def test_02_duplicate(self):self.reject_panel(lambda p:p['free'].append(p['free'][0]))
 def test_03_missing(self):self.reject_panel(lambda p:p['oracle'].pop())
 def test_04_unknown_owner(self):self.reject_panel(lambda p:p['free'][0].update(owner='x'))
 def test_05_target_field(self):self.reject_panel(lambda p:p['free'][0].update(expected=[EOS]))
 def test_06_answer_text(self):
  def inject(p):
   x=p['free'][0];x['prompt']+=' '+p['teacher'][0]['target_text'];x['prompt_ids']=self.bpe.encode(x['prompt'])
  self.reject_panel(inject)
 def test_07_answer_id(self):self.reject_panel(lambda p:p['free'][0]['prompt_ids'].append(p['teacher'][0]['target_ids'][0]))
 def test_08_wrong_source_span(self):self.reject_panel(lambda p:p['oracle'][0]['source_spans'][0].update(token_start=0))
 def test_09_wrong_target(self):self.reject_panel(lambda p:p['oracle'][0].update(expected=[EOS]))
 def test_10_unknown_known(self):
  def bad(p):
   n=next(x for x in p['oracle']if x['kind']=='unknown_conjunction');n['sources']=[p['facts'][0]['source']]
  self.reject_panel(bad)
 def test_11_conflict_one_source(self):self.reject_panel(lambda p:next(x for x in p['oracle']if x['kind']=='ambiguous_conflict')['sources'].pop())
 def test_12_group_leak(self):self.reject_panel(lambda p:p['group_atoms']['fit'].append(p['group_atoms']['calibration'][0]))
 def test_13_wrong_seed_pair(self):self.reject_panel(lambda p:p['owners'][0].update(seed=999))
 def test_14_exact(self):self.assertEqual(classify(self.fp,self.pos,receipt(self.fp,self.pos['expected']))['status'],PASS_POS)
 def test_15_eventful_abstention(self):self.assertEqual(classify(self.fn,self.neg,receipt(self.fn,[EOS]))['status'],PASS_NEG)
 def test_16_immediate_eos_positive(self):self.assertEqual(classify(self.fp,self.pos,receipt(self.fp,[EOS]))['status'],'IMMEDIATE_EOS')
 def test_17_premature_eos(self):self.assertEqual(classify(self.fp,self.pos,receipt(self.fp,self.pos['expected'][:1]+[EOS]))['status'],'PREMATURE_EOS')
 def test_18_overrun(self):self.assertEqual(classify(self.fp,self.pos,receipt(self.fp,self.pos['expected'][:-1]+[42,EOS]))['status'],'OVERRUN')
 def test_19_wrong_content(self):self.assertEqual(classify(self.fp,self.pos,receipt(self.fp,[42,EOS]))['status'],'WRONG_CONTENT')
 def test_20_negative_content(self):
  r=classify(self.fn,self.neg,receipt(self.fn,[42,EOS]));self.assertEqual(r['status'],'UNSUPPORTED_EMISSION');self.assertTrue(r['unsupported_content'])
 def test_21_silence(self):self.assertEqual(classify(self.fn,self.neg,receipt(self.fn,[None],'NO_EVENT'))['status'],'NO_EVENT')
 def test_22_continuation_silence(self):
  r=classify(self.fn,self.neg,receipt(self.fn,[42,None],'NO_EVENT'));self.assertEqual(r['status'],'CONTINUATION_NO_EVENT');self.assertTrue(r['unsupported_content'])
 def test_23_missing(self):self.assertEqual(classify(self.fp,self.pos,None)['status'],'UNAVAILABLE')
 def test_24_missing_eventful_scores(self):
  r=receipt(self.fp,[None],'UNAVAILABLE');r['decisions'][0]['eventful']=True
  self.assertEqual(classify(self.fp,self.pos,r)['status'],'UNAVAILABLE')
 def test_25_truncated(self):self.assertEqual(classify(self.fp,self.pos,receipt(self.fp,[42]*16,'MAX_TOKENS'))['status'],'TRUNCATED')
 def malformed(self,fn):
  r=receipt(self.fp,self.pos['expected']);fn(r);self.assertEqual(classify(self.fp,self.pos,r)['status'],'MALFORMED')
 def test_26_corrupt_score(self):self.malformed(lambda r:r['decisions'][0].update(score_f32_sha256='0'*64))
 def test_27_wrong_winner(self):self.malformed(lambda r:r['decisions'][0].update(selected=42))
 def test_28_wrong_prefix(self):self.malformed(lambda r:r['decisions'][1].update(prefix=[42]))
 def test_29_wrong_restoration(self):self.malformed(lambda r:r.update(restored_sha='0'*64))
 def test_30_target_input(self):self.malformed(lambda r:r.update(target_input=True))
 def test_31_wrong_ticks(self):self.malformed(lambda r:r['decisions'][1].update(physical_ticks=[999]))
 def test_32_wrong_prompt(self):self.malformed(lambda r:r['prompt_ids'].append(42))
 def test_33_nonfinite(self):
  def nan(r):
   raw=array.array('f',[float('nan')])*VOCAB_SIZE
   if sys.byteorder!='little':raw.byteswap()
   raw=raw.tobytes();r['decisions'][0].update(score_f32_sha256=hashlib.sha256(raw).hexdigest(),score_f32_b64=base64.b64encode(raw).decode())
  self.malformed(nan)
 def test_34_no_event_with_selection(self):self.malformed(lambda r:r['decisions'][0].update(eventful=False))
 def test_35_no_event_scores_not_abstention(self):
  r=receipt(self.fn,[None],'NO_EVENT');b,d=score(EOS);r['decisions'][0].update(score_f32_b64=b,score_f32_sha256=d)
  self.assertEqual(classify(self.fn,self.neg,r)['status'],'NO_EVENT')
 def stage_rows(self,owner,stage):
  return [receipt(self.f[x['case']],x['expected'] or [EOS]) for x in self.panel['oracle'] if x['owner']==owner and x['stage']==stage]
 def test_36_strict_stage_admission(self):
  owner=self.panel['owners'][0]['owner'];rows=self.stage_rows(owner,'pre_B')
  g=assess_stage(self.panel,owner,'pre_B',rows);self.assertTrue(g['passed']);self.assertEqual(g['counts'],{PASS_POS:36,PASS_NEG:39});self.assertTrue(g['next_stage'].startswith('B_TEACHER_ELIGIBLE'))
  g=assess_stage(self.panel,owner,'pre_B',rows[1:]);self.assertFalse(g['passed']);self.assertEqual(g['missing'],1)
 def test_37_stage_wrong_owner_and_duplicate(self):
  owner=self.panel['owners'][0]['owner'];rows=self.stage_rows(owner,'pre_B')
  # Refuse duplicate even if receipt bytes are valid; refuse mixed other stage.
  foreign=next(x for x in self.panel['oracle'] if x['owner']!=owner);f=self.f[foreign['case']];g=assess_stage(self.panel,owner,'pre_B',[rows[0],rows[0],receipt(f,foreign['expected'] or [EOS])]);self.assertFalse(g['passed']);self.assertGreater(g['duplicate_receipts'],0);self.assertEqual(g['foreign_receipts'],1)
 def test_38_mixed_checkpoint(self):
  owner=self.panel['owners'][0]['owner'];rows=self.stage_rows(owner,'pre_B');rows[0]['checkpoint_sha']=rows[0]['restored_sha']='a'*64
  self.assertFalse(assess_stage(self.panel,owner,'pre_B',rows)['checkpoint_consistent'])
 def test_39_conditional_old_new(self):
  owner=self.panel['owners'][0]['owner'];p={k:([x for x in self.panel[k] if x['owner']==owner]if k in ('owners','free','oracle')else self.panel[k]) for k in self.panel}
  pre=self.stage_rows(owner,'pre_B');post=self.stage_rows(owner,'post_B');good=examine(p,iter(pre+post));self.assertTrue(good['all_owners_conditionally_qualified'])
  # Good post-B cannot rescue failed pre-B.
  bad=examine(p,iter(post));self.assertFalse(bad['all_owners_conditionally_qualified']);self.assertEqual(bad['owners'][0]['status'],'BLOCKED_PRE_B_ACQUISITION_OR_NEGATIVE')
 def test_40_same_checkpoint_no_new_state(self):
  owner=self.panel['owners'][0]['owner'];p={k:([x for x in self.panel[k] if x['owner']==owner]if k in ('owners','free','oracle')else self.panel[k]) for k in self.panel}
  pre=self.stage_rows(owner,'pre_B');post=self.stage_rows(owner,'post_B')
  for r in post:r['checkpoint_sha']=r['restored_sha']='1'*64
  self.assertFalse(examine(p,iter(pre+post))['owners'][0]['qualified'])
 def test_41_missing_all_unassessed(self):
  r=examine(self.panel,[]);self.assertFalse(r['all_owners_conditionally_qualified']);self.assertEqual(len(r['cases']),1800);self.assertEqual(set(x['status']for x in r['cases'].values()),{'UNAVAILABLE'})

 def test_42_free_stage_packet_only(self):
  owner=self.panel['owners'][0]['owner'];p=export_free(self.panel,owner,'pre_B');self.assertEqual(len(p['rows']),75);self.assertTrue(all(set(r)==FREE_KEYS for r in p['rows']));self.assertNotIn('teacher',p);self.assertNotIn('oracle',p)
 def test_43_teacher_stage_admission(self):
  owner=self.panel['owners'][0]['owner'];a=export_teacher(self.panel,owner,'A');self.assertEqual(a['waves'],3);self.assertEqual(len(a['rows']),12);self.assertTrue(all(r['phase']=='A' for r in a['rows']))
  with self.assertRaises(ValueError):export_teacher(self.panel,owner,'B')
  with self.assertRaises(ValueError):export_teacher(self.panel,owner,'B',[])
  b=export_teacher(self.panel,owner,'B',self.stage_rows(owner,'pre_B'));self.assertEqual(b['required_start_checkpoint_sha'],'1'*64);self.assertTrue(all(r['phase']=='B' for r in b['rows']))
 def test_44_teacher_occurrence_mismatch(self):self.reject_panel(lambda p:p['teacher'][0].update(occurrence=p['teacher'][1]['occurrence']))

if __name__=='__main__':unittest.main()
