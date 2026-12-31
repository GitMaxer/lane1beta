"""M409 matched actual GPT2 encoder source capture across shared and detached.
Run in separate PYTHONPATH roots; comparison of exact source addresses and
HMT coordinate hashes, not whole runtime or Wave42 consumer qualification.
"""
import argparse,json,importlib
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
VOCAB_SHA='196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
MERGES_SHA='1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'
def pin(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def run(seed,assets,module):
    v=assets/'data/gpt2/vocab.json';m=assets/'data/gpt2/merges.txt';assert sha256(v.read_bytes()).hexdigest()==VOCAB_SHA and sha256(m.read_bytes()).hexdigest()==MERGES_SHA
    e=CompositionalVSABPEEncoder(str(v),str(m),seed=seed);ids=tuple(map(int,np.random.default_rng(seed).choice(e.vocab_size,4096,replace=False)))
    before=(pin(e.w_proj),pin(e.base_active_bins),pin(e.hashed_sdr.micro_weights),e.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    x=module.compile_native_tokens(e,ids)
    after=(pin(e.w_proj),pin(e.base_active_bins),pin(e.hashed_sdr.micro_weights),e.hashed_sdr.learn_updates,pin(torch.random.get_rng_state()))
    assert before==after
    return dict(seed=seed,tokens=len(ids),ids_sha=sha256(np.asarray(ids,dtype='<u4').tobytes()).hexdigest(),bins_sha=sha256(x.bins.tobytes()).hexdigest(),coordinates_sha=sha256(x.coordinates.tobytes()).hexdigest(),weights_unchanged=True,source_hashes=before[:3])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--module',choices=('ziwago.core.harmonic_microzones','detached_hmt'),required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);m=importlib.import_module(a.module);panels=[run(s,a.assets,m)for s in(409101,409111,409121)];a.out.write_text(json.dumps(panels,indent=2,sort_keys=True)+'\n')
