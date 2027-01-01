"""Exclusive disposable native source panel. 24 disjoint base token IDs.
Actual HMT compile + native sensory projection; no language scoring or SLL training.
"""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from blue_contact_native.upstream.native_audit import Source
from blue_contact_native.upstream.agn import AGNEncoder
from blue_contact_native.upstream.native_adapter import digest
from agn2_native.actual_agn2 import owner
from ziwago.core.sdr import CompositionalVSABPEEncoder

N=25
BASE=((0,1,2),(1,0,2),(3,4,5),(3,5,4),(6,2,7),(7,2,6),(0,4,7),(7,4,0))
FIT=tuple(tuple(i for i in k) for k in BASE)
CAL=tuple(tuple(i+8 for i in k) for k in BASE)
HELD=tuple(tuple(i+16 for i in k) for k in BASE)
PAIRS=tuple((i,i+1) for i in range(0,len(BASE),2))
assert set(sum(FIT,()))&set(sum(CAL,()))==set(sum(FIT,()))&set(sum(HELD,()))==set(sum(CAL,()))&set(sum(HELD,()))==set()

def expanded_owner(seed,root,*,vsa_seed=None):
    root=Path(root);vocab={chr(97+i):i for i in range(N)}
    root.joinpath('vocab.json').write_text(json.dumps(vocab));root.joinpath('merges.txt').write_text('#version: 0.2\n')
    q=owner(seed,root,1.)
    q.vsa_encoder=CompositionalVSABPEEncoder(str(root/'vocab.json'),str(root/'merges.txt'),n_base=N,seed=seed+7000 if vsa_seed is None else vsa_seed)
    q._id_to_token_raw={v:k for k,v in vocab.items()};q.eos_token_id=N-1;q._vec64_cache={}
    q.tokenizer_sha256=sha256(root.joinpath('vocab.json').read_bytes()+root.joinpath('merges.txt').read_bytes()).hexdigest()
    return q

class ExpandedSource(Source):
    def __init__(self,q,seed):
        self.encoder=AGNEncoder(seed+910);self.codec=None;self.event_budget=None
        self.table=q.vsa_encoder.compile_harmonic_microzones(list(range(N))).flat.copy();self.table_sha=digest(self.table)
        self.cues=tuple(q.vsa_encoder.project_token_to_cortex(i).detach().float().clone() for i in range(N));self.cue_sha=digest(torch.stack(self.cues))
        if len({digest(x) for x in self.table})!=N or len({digest(x) for x in self.cues})!=N:raise RuntimeError('source collision')
