import repeat3681_runner as runner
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
 new={hashlib.sha256(e.raw).hexdigest()for e in events[0]+events[1]}
 for prior in ('run3677b/fresh3677.jsonl','run3679/fresh3679.jsonl'):
  p=Path(__file__).with_name(prior.split('/')[0])/prior.split('/')[1]
  assert not new&{d['raw_sha256']for d in json.loads(p.open().readline())['source_declaration']}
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
 print('component checks pass',runtime_source_sha256(),PIN)
 print('source helpers',[(m.__name__,m.__file__,runner.sha(m.__file__)) for m in set(runner.prior.PINS)|set(runner.orig.PINS)|{runner.sq,runner.sw,runner.ct}])
if __name__=='__main__':check()
