"""M380 exact packed FIT bipolar basis on actual stock cues and observed source updates."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,input_weights
from .benchmark_corpus_hdc_geometry import source
from .benchmark_observed_projection_stock_cue import packets_for
from .corpus_ppmi_primitives import prior
from .corpus_context_bank import ContextBank,contribution
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .packed_context_projection import PackedBipolarProjection
from .corpus_source_archive import export_source_archive,restore_source_archive
def run(core,seed,data,docs,assets):
    vocab,fit,*_=data;fixed=input_weights(core);clock=int(core.chemistry.tick)
    from ziwago.organism.trainer_handoff import data_sha256
    snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w)for w in vocab],dtype=np.float64)
    finally:core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root
    parts,tokens=packets_for(assets,docs,vocab,seed);ref=contribution(fit[0],len(vocab),3)
    for x in fit[1:]:ref+=contribution(x,len(vocab),3)
    basis=ObservedProjectionBasis(prior(ref,.75),parts[0],width=256,seed=seed);bp=basis.pin();proj=basis.matrix(expected_pin=bp);t=time.perf_counter();packed=PackedBipolarProjection.observe(proj);pack_sec=time.perf_counter()-t
    owners=[];times=[]
    for p in (proj,packed):
        t=time.perf_counter();owners.append(ContextBank(keys,p,fit,parts[1],radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5));times.append(time.perf_counter()-t)
    a,b=owners;assert a.pin()==b.pin() and np.array_equal(a._fields,b._fields)
    rng=np.random.default_rng(seed);sample=rng.choice(len(vocab),128,replace=False);check=0
    def audit():
        nonlocal check
        pa,pb=a.pin(),b.pin();la=ProjectionQualifiedContext(basis,a,expected_basis=bp,expected_bank=pa);lb=ProjectionQualifiedContext(basis,b,expected_basis=bp,expected_bank=pb)
        for i in sample:
            x,y=la.read(keys[i],expected_basis=bp,expected_bank=pa),lb.read(keys[i],expected_basis=bp,expected_bank=pb)
            assert (x is None)==(y is None)
            if x is not None:assert x[0]==y[0] and np.array_equal(x[1],y[1])
            check+=1
    audit();withdraw=[];old=a.pin()
    for packet in parts[1][:3]:
        times2=[]
        for owner in (a,b):
            t=time.perf_counter();owner.revoke(packet.source,expected_pin=owner.pin());times2.append(time.perf_counter()-t)
        assert a.pin()==b.pin() and np.array_equal(a._fields,b._fields);withdraw.append(times2);audit()
    blob,stamp=export_source_archive(a,expected_pin=a.pin());t=time.perf_counter();r=restore_source_archive(blob,keys,packed,expected_archive=stamp,expected_owner=a.pin());restore=time.perf_counter()-t
    assert np.array_equal(r._fields,b._fields) and r.pin()==b.pin() and input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,tokens=tokens,projection_dense=int(proj.nbytes),projection_packed=packed.nbytes,packing_seconds=pack_sec,build_seconds=times,withdrawal_seconds=withdraw,all_field_rows_exact=len(vocab)*5,query_exact=check,restore_seconds=restore,archive_bytes=len(blob))
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);docs,*_=source(a.assets);panels=[]
    for seed in (380101,380111,380121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,docs,a.assets);panels.append(x);print(x,flush=True)
        finally:core.close()
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual source-disjoint FIT/support corpus, exact packed bipolar coefficients and stock cue equivalence; no runtime deployment',panels=panels),indent=2,sort_keys=True)+'\n')
