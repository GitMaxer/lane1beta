"""Read-only admission audit for declared sparse block geometry, not migration."""
import json
from pathlib import Path
import tempfile

import torch

from ziwago.core.sdr import HashedCorticalSDREncoder,CompositionalVSABPEEncoder
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def digest(obj):return data_sha256(export_runtime_tree(obj))


def orbit_audit(width, *, count=2048, seed=19):
    e=HashedCorticalSDREncoder(vocab_size=count,n_sdr=8*width,n_modules=8,active_per_module=5,seed=seed)
    t=torch.arange(count,dtype=torch.long)
    before=digest(e)
    # Independent modular period oracle for the actual hashed stride.
    raw=(t[:,None]+1)*e.hash_primes2[None,:]+31*e.hash_offsets[None,:]
    step=(((raw^(raw>>11)^(raw>>5)).abs()*2+1)%width)
    period=width//torch.gcd(step,torch.full_like(step,width))
    # The physical candidate window repeats when it exceeds this orbit.
    repeats=period<e.window_size
    guaranteed_short=period<e.active_per_module
    actual=e.encode_tokens(t).view(count,8,width).sum(-1).long()
    short=actual<e.active_per_module
    assert not bool((short & ~repeats).any())
    assert not bool((guaranteed_short & ~short).any())
    assert digest(e)==before
    where=short.nonzero()
    examples=[dict(tid=int(i),module=int(m),period=int(period[i,m]),active=int(actual[i,m]))
              for i,m in where[:4]]
    return dict(width=width,count=count,window=e.window_size,active=e.active_per_module,
                windows_with_repeated_addresses=int(repeats.sum()),
                guaranteed_deficient_windows=int(guaranteed_short.sum()),
                actual_deficient_windows=int(short.sum()),
                tokens_with_deficit=int(short.any(1).sum()),
                min_active=int(actual.min()),examples=examples,
                unchanged_owner=True)


def base_witness(directory:Path, width=12, count=64):
    vocab=directory/"vocab.json";merges=directory/"merges.txt"
    vocab.write_text(json.dumps({f"token{i}":i for i in range(count)}))
    merges.write_text("#version: 0.2\n")
    e=CompositionalVSABPEEncoder(str(vocab),str(merges),n_base=count,n_sdr=8*width,
                                 n_modules=8,active_per_module=5,d_out=64,seed=19)
    before=digest(e)
    actual=e.hashed_sdr.encode_tokens(torch.arange(count)).bool().view(count,8,width)
    stored=torch.stack([e.encode_token_id(i) for i in range(count)]).bool().view(count,8,width)
    invented=stored&~actual;lost=actual&~stored
    assert not bool(lost.any())
    assert digest(e)==before
    examples=[]
    for i,m in invented.any(-1).nonzero()[:6]:
        examples.append(dict(tid=int(i),module=int(m),
           actual=actual[i,m].nonzero().flatten().tolist(),
           stored=stored[i,m].nonzero().flatten().tolist(),
           unobserved= invented[i,m].nonzero().flatten().tolist()))
    return dict(width=width,count=count,affected_tokens=int(invented.any(2).any(1).sum()),
                invented_addresses=int(invented.sum()),lost_addresses=int(lost.sum()),
                examples=examples,unchanged_owner=True)


def run():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        return dict(scope="custom geometry CPU diagnostic only, never actual G3",
                    orbits=[orbit_audit(w) for w in (8,12,16,24,32,37,48,64,96,128,255,256)],
                    custom_base=base_witness(Path(d),12),canonical_base=base_witness(Path(d),256),
                    default_mapping_changed=False,geometry_migration_permitted=False)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
