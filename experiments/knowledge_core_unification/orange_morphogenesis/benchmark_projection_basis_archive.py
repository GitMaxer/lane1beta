"""M381 independent three-panel compact basis restore under actual native cues."""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,input_weights
from .benchmark_corpus_hdc_geometry import source
from .benchmark_observed_projection_stock_cue import packets_for
from .corpus_ppmi_primitives import prior
from .corpus_context_bank import ContextBank,contribution
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .projection_basis_archive import seal,restore
from .knowledge_numeric_primitives import digest_array
def run(core,seed,data,docs,assets):
    vocab,fit,*_=data;fixed=input_weights(core);clock=int(core.chemistry.tick)
    from ziwago.organism.trainer_handoff import data_sha256
    snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w)for w in vocab],dtype=np.float64)
    finally:core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root
    parts,tokens=packets_for(assets,docs,vocab,seed);ref=contribution(fit[0],len(vocab),3)
    for x in fit[1:]:ref+=contribution(x,len(vocab),3)
    pr=prior(ref,.75);t=time.perf_counter();basis=ObservedProjectionBasis(pr,parts[0],width=256,seed=seed);train=time.perf_counter()-t;bp=basis.pin()
    expected=dict(expected_owner=bp,expected_prior=digest_array(pr),expected_fit_pins={x.source:x.pin for x in parts[0]})
    t=time.perf_counter();blob,h=seal(basis,expected_owner=bp);seal_sec=time.perf_counter()-t
    t=time.perf_counter();received=restore(blob,expected_archive=h,**expected);restore_sec=time.perf_counter()-t;assert seal(received,expected_owner=bp)==(blob,h)
    dense=basis.matrix(expected_pin=bp);pack=received.matrix(expected_pin=bp);assert np.array_equal(dense,pack.decode_rows(slice(None)))
    owners=[ContextBank(keys,p,fit,parts[1],radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5)for p in (dense,pack)];a,b=owners;assert a.pin()==b.pin() and np.array_equal(a._fields,b._fields)
    rng=np.random.default_rng(seed);sample=rng.choice(len(vocab),128,replace=False);check=0;qualified=0
    def audit():
        nonlocal check,qualified
        la=ProjectionQualifiedContext(basis,a,expected_basis=bp,expected_bank=a.pin());lb=ProjectionQualifiedContext(received,b,expected_basis=bp,expected_bank=b.pin())
        for i in sample:
            x,y=la.read(keys[i],expected_basis=bp,expected_bank=a.pin()),lb.read(keys[i],expected_basis=bp,expected_bank=b.pin());assert (x is None)==(y is None)
            if x is not None:assert x[0]==y[0] and np.array_equal(x[1],y[1]);qualified+=1
            check+=1
        return la,lb
    audit()
    for owner in owners:owner.revoke(parts[1][0].source,expected_pin=owner.pin())
    assert a.pin()==b.pin() and np.array_equal(a._fields,b._fields);la,lb=audit()
    src=parts[0][0];q=basis.withdraw(src.source,expected_pin=bp,expected_source=src.pin);qq=received.withdraw(src.source,expected_pin=bp,expected_source=src.pin);assert q==qq
    for lease,owner in ((la,a),(lb,b)):
        assert all(lease.read(keys[i],expected_basis=bp,expected_bank=owner.pin())is None for i in sample)
    bad=blob[:-1]+bytes([blob[-1]^1]);refusals=0
    for raw,stamp,kw in ((blob,h,expected|{'expected_owner':q}),(bad,sha256(bad).hexdigest(),expected),(blob,h,expected|{'expected_fit_pins':{}})):
        try:restore(raw,expected_archive=stamp,**kw)
        except ValueError:refusals+=1
        else:raise AssertionError('unsafe learned basis archive accepted')
    z,zh=seal(basis,expected_owner=q);rr=restore(z,expected_archive=zh,**(expected|{'expected_owner':q}));assert rr.matrix(expected_pin=q)is None and seal(rr,expected_owner=q)==(z,zh)
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,tokens=tokens,archive_bytes=len(blob),dense_bytes=dense.nbytes,fit_sources=len(parts[0]),train_seconds=train,seal_seconds=seal_sec,restore_seconds=restore_sec,coefficient_exact=int(dense.size),query_exact=check,qualified=qualified,blocked_reads=2*len(sample),refusals=refusals,blocked_archive_exact=True)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);docs,*_=source(a.assets);panels=[]
    for seed in (381101,381111,381121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,docs,a.assets);panels.append(x);print(x,flush=True)
        finally:core.close()
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='independent actual observed FIT source basis archive restore; exact coefficients, held stock cues, support/FIT revocation, trusted external pins',panels=panels),indent=2,sort_keys=True)+'\n')
