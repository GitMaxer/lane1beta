import v18_within3679_runner_v2 as runner
import torch,hashlib
from pathlib import Path
from equal_dose import *
from phase_sham import sham
from phase_error import contrast
from credit import PIN,native_update
from ziwago.organism.trainer_handoff import runtime_source_sha256
import inspect
def check():
 from source_pins import verify_pins
 verify_pins(Path(__file__).resolve().parents[2]/"lane1-shared-md4")
 assert runtime_source_sha256()==runner.orig.ar.RUNTIME
 assert hashlib.sha256(inspect.getsource(native_update).encode()).hexdigest()==PIN
 assert all(runner.sha(m.__file__)==h for m,h in(runner.prior.PINS|runner.orig.PINS).items())
 events=runner.all_sources(); assert len(events[0])==27 and len(events[1])==24
 import json
 vocab=json.loads(Path('/tmp/lane1-ask-assets/data/gpt2/vocab.json').read_text())
 assert tuple(vocab['Ġ'+n]for n in runner.NAMES)==runner.NAME_IDS
 assert tuple(vocab['Ġ'+n]for n in runner.COLORS)==runner.COLOR_IDS
 for wave in range(1,10):
  schedule=runner.rp.schedule(events[0],(wave-1)%3+1)
  assert len(schedule)==32 and all(t.split=='train'for t in schedule)
 assert len({e.raw for e in events[0]+events[1]})==51
 ref=[dict(lesson_id=str(i//2),position=i%2,role=ROLES[i%2],target=7,applied_native_norm=1.)for i in range(192)]
 for exact in (True,False):
  ledger=EqualDoseLedger(ref)
  for r in ref:ledger.settle(r,min(ledger.offer(r),1.) if exact else 0.)
  assert ledger.summary()['qualified']==exact
 for role in ROLES+('CONTINUE',):
  e=torch.randn(50257,dtype=torch.float32, generator=torch.Generator().manual_seed(765));e[7]=3;e[-1]=-3
  sh,rec=sham(e,7,50256,role,'test',0)
  cand,_=contrast(e,7,50256,role)
  assert abs(float(e.double()@sh.double()/(e.double().norm()*sh.double().norm())-e.double()@cand.double()/(e.double().norm()*cand.double().norm())))<2e-6
  assert abs(float(sh.double().norm()/e.double().norm())-1)<2e-6
  if role=='ONSET':assert rec['actual_distractors'] and not (set(rec['actual_distractors'])&{7,50256})
  else:assert torch.equal(sh,e)
 from temporal_dose_v18 import match_slot,Slot,Reference,Actual,TemporalDoseLedger
 from v18_adapter import V18Ledger,sha_obj
 from live_v18_credit import raw_f32
 assert hashlib.sha256(Path(__file__).with_name('temporal_dose_v18.py').read_bytes()).hexdigest()=='f6a1a1c8ea4c8fedd4384d2b559f0745e9ab11470bc715649a0c971090a7c29b'
 # Pure tensor test of the actual native writer and V18 certificate; no owner.
 rng=torch.Generator().manual_seed(8873)
 W=torch.randn(16,50257,generator=rng)*.02;read=torch.randn(16,generator=rng);err=torch.randn(50257,generator=rng)
 sha0=raw_f32(W)['sha256'];z=match_slot(W,read,err,.02,.025)
 assert raw_f32(W)['sha256']==sha0 and z['qualified']
 _,applied=native_update(W,read*z['scale'],err,.02,optimizer='sgd',weight_decay=0.)
 assert applied==z['actual'] and raw_f32(W)['sha256']==z['certificate']['expected_after']
 # Independent chronological path and phase-prefix no carry.
 h='0'*64
 sl=[Slot(i,h,f'lesson{i}',0,'ONSET',h)for i in range(2)]
 v=TemporalDoseLedger([Reference(t,1.,True,h)for t in sl])
 first=v.settle(Actual(sl[0],False,0.,0,1,h,h,0,h))
 assert not first['slot_qualified'] and abs(v.offer(sl[1])-.65)<1e-12
 second=v.settle(Actual(sl[1],True,.65,1,2,h,h,1,h))
 assert second['slot_qualified'] and not second['prefix_qualified'] and not v.summary()['qualified']
 # Ask adapter uses actual schedule-shaped fixture and independently joined
 # stock writer records; mutation of V18's native object must be refused.
 names=runner.NAMES;colors=runner.COLORS
 ae,be,truth=runner.all_sources();case={}
 for event in be:
  response=truth[event.source_id];case[event.source_id]=dict(prompt=event.prompt,split=event.split,response_ids=[runner.COLOR_IDS[colors.index(response)]])
 refs=[];wr=[];i=0;prev=h
 for wave in range(4,7):
  for j,event in enumerate(runner.rp.schedule(be,wave-3)):
   for pos in (0,1):
    target=case[event.source_id]['response_ids'][0]if pos==0 else 50256
    after=hashlib.sha256(str(i).encode()).hexdigest();ticks=list(range(961+i*4,965+i*4));lesson=f'wave{wave}-{j}-{event.source_id}'
    z=dict(lesson_id=lesson,position=pos,role='ONSET'if pos==0 else'STOP',target=target,ticks=ticks,scored=True,w_before=prev,w_after=after,w_applied=.01)
    refs.append(dict(z,applied_native_norm=.01,writer_receipt_sha=sha_obj(z)));wr.append(dict(receipt=z));prev=after;i+=1
 wrap=V18Ledger(refs,case,wr,dict(raw_W_sha=h,clock=960,owner=h))
 assert abs(wrap.offer(refs[0])-.0065)<1e-12
 r0=dict(wr[0]['receipt'],scored=False,w_after=h,w_applied=0.)
 assert not wrap.settle(r0,0.)['slot_qualified'] and abs(wrap.offer(refs[1])-.0065)<1e-12
 wrap.v.fraction=.5
 try:wrap.offer(refs[1]);raise AssertionError('mutated fraction accepted')
 except ValueError:pass
 from within_owner_fields_v2 import ObservedParity,EXPECTED_PRIOR
 import json
 op=ObservedParity(Path(__file__).with_name('run3679')/'fresh3679.jsonl')
 for line in (Path(__file__).with_name('runV18')/'v18_exposed3679.jsonl').open():op.observe(json.loads(line))
 # The initial v1 pre-start mechanical failure involved live tuple-valued
 # BID lists vs JSON arrays, not changed source/owner. Prove only canonical
 # representation equivalence accepted and actual altered BPE/owner refused.
 import copy
 original=json.loads((Path(__file__).with_name('run3679')/'fresh3679.jsonl').open().readline());live=copy.deepcopy(original)
 for c in live['cases']:
  c['prompt_ids']=tuple(c['prompt_ids']);c['response_ids']=tuple(c['response_ids'])
 assert live['cases']!=original['cases']
 op.observe(live)
 bad=copy.deepcopy(live);bad['cases'][0]['prompt_ids']=(bad['cases'][0]['prompt_ids'][0]+1,)+bad['cases'][0]['prompt_ids'][1:]
 for changed in (bad,dict(live,owner='0'*64)):
  try:op.observe(changed);raise AssertionError('modified actual inventory accepted')
  except RuntimeError:pass
 # Prior strict refusal occurred before B-before-B, margin floor and span,
 # hence deliberately fails the complete pre-B observed parity; A receipts exact.
 r=op.result();assert not r['all_observed_receipts_exact'] and all(z['actual']==z['exact'] for z in r['stages'].values())
 # Independent prior observed reference itself must pass (omit arm records).
 op=ObservedParity(Path(__file__).with_name('run3679')/'fresh3679.jsonl')
 for line in (Path(__file__).with_name('run3679')/'fresh3679.jsonl').open():op.observe(json.loads(line))
 assert op.result()['all_observed_receipts_exact']
 # Source-only field export + independent exact typed Merkle verifier fixture.
 import tempfile
 from within_owner_fields_v2 import fields_file
 from stream_fields import verify_one
 with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)as d:
  snap=dict(runtime_version=19,core=dict(_apical_episode_cache=None,language_memory_records=[dict(observed_at='2026-12-30T00:00:00+00:00',pair_id='fixture')]),rng=dict(torch=torch.tensor([1,2],dtype=torch.uint8)),organism_python_rng=[1,2,3])
  ix=fields_file(Path(d),'fixture_historical',snap,lambda:None)
  st=verify_one(Path(d)/ix['file'],ix,())
  assert st['raw_owner']==ix['raw_owner']and st['field_merkle']==ix['field_merkle']and st['fields']==ix['fields']
 print('historical observed receipt gate and full field fingerprint fixture verified, prior strict refusal retained')
 print('V18 actual native isolated W certificate and strict non-carry/pin fixture passed')
 print('component checks pass',runtime_source_sha256(),PIN)
 print('source helpers',[(m.__name__,m.__file__,runner.sha(m.__file__)) for m in set(runner.prior.PINS)|set(runner.orig.PINS)|{runner.sq,runner.sw,runner.ct}])
if __name__=='__main__':check()
