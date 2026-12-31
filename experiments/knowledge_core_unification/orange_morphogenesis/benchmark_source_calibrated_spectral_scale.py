"""M386 actual native64 routing of independently CAL-qualified 512D scaling.
Fresh 512D training (not nested 1024), same bank/source support and prefix
controls. CAL withdrawal blocks derived field without changing base receipts.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,input_weights
from .benchmark_corpus_hdc_geometry import source,evaluate
from .benchmark_observed_projection_stock_cue import packets_for
from .corpus_ppmi_primitives import prior
from .corpus_context_bank import ContextBank,contribution
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .packed_context_projection import PackedBipolarProjection
from .source_calibrated_spectral_scale import SourceCalibratedSpectralScale,ScaledProjectionLease
def run(core,seed,data,docs,sl,assets):
    vocab,ref,*_=data;ix={w:i for i,w in enumerate(vocab)};fixed=input_weights(core);clock=int(core.chemistry.tick)
    from ziwago.organism.trainer_handoff import data_sha256
    snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w)for w in vocab],dtype=np.float64)
    finally:core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root
    parts,tokens=packets_for(assets,docs,vocab,seed);r=contribution(ref[0],len(vocab),3)
    for x in ref[1:]:r+=contribution(x,len(vocab),3)
    pr=prior(r,.75);pools=[[],[],[]]
    for x in parts[0]:
        g=int(sha256(x.source.encode()).hexdigest()[:8],16)%10;pools[0 if g<6 else 1 if g<8 else 2].append(x)
    t=time.perf_counter();basis=ObservedProjectionBasis(pr,pools[0],width=512,seed=seed);fit_sec=time.perf_counter()-t;bp=basis.pin();t=time.perf_counter();scale=SourceCalibratedSpectralScale(basis,pr,pools[1],pools[2],expected_basis=bp,seed=seed);cal_sec=time.perf_counter()-t;sp=scale.pin();bank=ContextBank(keys,PackedBipolarProjection.observe(basis.matrix(expected_pin=bp)),ref,parts[1],radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);mp=bank.pin();raw=ProjectionQualifiedContext(basis,bank,expected_basis=bp,expected_bank=mp);scaled=ScaledProjectionLease(scale,bank,expected_scale=sp,expected_bank=mp)
    rows=[(ix[r['word1']],ix[r['word2']],float(r['SimLex999']),r['POS'],float(r['Assoc(USF)']))for r in sl if r['word1']in ix and r['word2']in ix];common=sorted(set(x for r in rows for x in r[:2]));a=np.zeros((len(vocab),512));b=np.zeros_like(a);pre={}
    for i in common:
        x=raw.read(keys[i],expected_basis=bp,expected_bank=mp);y=scaled.read(keys[i],expected_scale=sp,expected_bank=mp);assert (x is None)==(y is None)
        if x is None:continue
        assert x[0]==y[0] and y[2]==sp and np.array_equal(x[1]*scale._weights,y[1]);a[i]=x[1];b[i]=y[1];pre[i]=x
    observed={k:evaluate(v,rows)for k,v in (('raw256prefix',a[:,:256]),('raw512',a),('calibrated512',b))}
    src=pools[1][0];q=scale.withdraw(src.source,expected_scale=sp,expected_source=src.pin);blocked=0;unchanged=0
    for i,x in pre.items():
        assert scaled.read(keys[i],expected_scale=sp,expected_bank=mp)is None and scaled.read(keys[i],expected_scale=q,expected_bank=mp)is None;blocked+=2
        y=raw.read(keys[i],expected_basis=bp,expected_bank=mp);assert x[0]==y[0] and np.array_equal(x[1],y[1]);unchanged+=1
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock and bank.pin()==mp and basis.pin()==bp
    return dict(seed=seed,tokens=tokens,fit_cal_articles=[len(x)for x in pools],fit_seconds=fit_sec,cal_seconds=cal_sec,cal_rows=scale.cal_rows,selected_power=scale.power,cal_scores=scale.scores,quality=observed,qualified=len(pre),base_unchanged=unchanged,blocked_scaled_reads=blocked,weights_bytes=scale._weights.nbytes)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);docs,_,_,_,_,sl=source(a.assets);panels=[]
    for seed in (386101,386111,386121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,docs,sl,a.assets);panels.append(x);print(x,flush=True)
        finally:core.close()
        a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='actual stock Flat64 cue, independent FIT/CAL/support, calibrated 512D source-bound derived field, exact base retention after CAL revocation; no physiological semantic improvement claim',panels=panels),indent=2,sort_keys=True)+'\n')
