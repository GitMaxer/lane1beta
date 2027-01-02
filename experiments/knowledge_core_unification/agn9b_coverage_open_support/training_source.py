"""Disposable source expansion; no HKB/SLL/decoder reads or writes.
Only the existing native HMT encoder in the fresh fixture is reinitialized
for a wider independent source cohort, before any physical exposure.
"""
from hashlib import sha256
import json
from pathlib import Path
import torch
from blue_contact_native.upstream.native_audit import Source
from blue_contact_native.upstream.agn import AGNEncoder
from blue_contact_native.upstream.native_adapter import digest
from ziwago.core.sdr import CompositionalVSABPEEncoder
N=41
class TrainingSource(Source):
 def __init__(self,q,seed,root):
  p=Path(root);vocab={chr(97+i) if i<25 else 'abstract_'+str(i):i for i in range(N)}
  (p/'training_vocab.json').write_text(json.dumps(vocab));(p/'training_merges.txt').write_text('#version: 0.2\n')
  # This is local source construction for a disposable Flat, not a change
  # to the authoritative native lexicon, SLL or persistent model.
  enc=CompositionalVSABPEEncoder(str(p/'training_vocab.json'),str(p/'training_merges.txt'),n_base=N,seed=seed+7000)
  self.encoder=AGNEncoder(seed+910);self.codec=None;self.event_budget=None
  self.table=enc.compile_harmonic_microzones(list(range(N))).flat.copy();self.table_sha=digest(self.table)
  self.cues=tuple(enc.project_token_to_cortex(i).detach().float().clone().to(q.moe_cortex.columns[0].pyr.noise.device) for i in range(N));self.cue_sha=digest(torch.stack(self.cues))
  if len({digest(x) for x in self.table})!=N or len({digest(x) for x in self.cues})!=N:raise RuntimeError('source collision')
