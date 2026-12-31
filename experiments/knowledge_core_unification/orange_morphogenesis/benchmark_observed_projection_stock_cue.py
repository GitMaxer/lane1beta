"""M379 actual stock cue to independently learned bipolar context geometry.
Large source-disjoint FIT/support articles, pinned prior, FIT source
authority and guarded current corpus receipts. No human audit fitting.
Learned256 vs random256 and wider random1024; exact local support update,
projection FIT source withdrawal invalidates guarded reads.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,input_weights
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WIKI_URL,SIM_SHA,evaluate,matrices
from .benchmark_corpus_scale_ppmi import stream,W103_SHA,W103_URL
from .corpus_ppmi_primitives import prior
from .corpus_context_bank import ContextBank,PackedPacket,contribution
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
def packets_for(assets,docs,vocab,seed):
    path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA;ix={w:i for i,w in enumerate(vocab)};exclude={tuple(d[0])for d in docs if d};parts=[[],[]];tokens=[0,0];total=0
    for title,doc,_ in stream(path,exclude):
        group=int(int(sha256(repr((seed,title)).encode()).hexdigest()[:8],16)%5!=0);rows=[np.asarray([ix.get(w,-1)for w in row],dtype=np.int32)for row in doc];size=sum(map(len,rows));total+=size;tokens[group]+=size;pin=sha256(repr(title).encode()).hexdigest();parts[group].append(PackedPacket.observe(f'{W103_SHA}:article:{pin}',rows))
        if total>=10_000_000:break
    return parts,tokens
def run(core,seed,data,sl,docs,encoded):
    vocab,fit,_,weights,ids,graph,sources,records,membership=data;ix={w:i for i,w in enumerate(vocab)};fixed=input_weights(core);clock=int(core.chemistry.tick)
    from ziwago.organism.trainer_handoff import data_sha256
    snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    try:keys=np.asarray([key(w)for w in vocab],dtype=np.float64)
    finally:core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root
    parts,tokens=packets_for(ASSET_DIR,docs,vocab,seed);print(seed,'actual source split',tokens,flush=True)
    ref=contribution(fit[0],len(vocab),3)
    for x in fit[1:]:ref+=contribution(x,len(vocab),3)
    p=prior(ref,.75);t=time.perf_counter();basis=ObservedProjectionBasis(p,parts[0],width=256,seed=seed);bp=basis.pin();train=time.perf_counter()-t
    rows=[(ix[r['word1']],ix[r['word2']],float(r['SimLex999']),r['POS'],float(r['Assoc(USF)']))for r in sl if r['word1']in ix and r['word2']in ix];common=sorted(set(x for r in rows for x in r[:2]));res={};learned=None;lease=None
    for mode,proj in [('learned256',basis.matrix(expected_pin=bp)),('random256',codes(len(vocab),256,147256)),('random1024',codes(len(vocab),1024,148024))]:
        t=time.perf_counter();b=ContextBank(keys,proj,fit,parts[1],radius=3,exponent=.75,shift=1.,min_sources=2,min_cos=.9999,min_margin=1e-5);build=time.perf_counter()-t;pred=np.zeros((len(vocab),proj.shape[1]));qualified=0
        if mode=='learned256':learned=b;lease=ProjectionQualifiedContext(basis,b,expected_basis=bp,expected_bank=b.pin())
        for i in common:
            cue=key(vocab[i])
            if mode=='learned256':
                z=lease.read(cue,expected_basis=bp,expected_bank=b.pin())
                if z is None:continue
                q0,v=z
            else:
                q0=b.admit_prepared(cue,expected_pin=b.pin())
                if q0 is None:continue
                v=b.resolve_prefix_prepared(q0,cue,b.projection_width(),expected_pin=b.pin())
                if v is None:continue
            if q0.row!=i:raise AssertionError('stock cue wrong route')
            pred[i]=v;qualified+=1
        res[mode]=dict(qualified_words=qualified,similarity=evaluate(pred,rows),build_seconds=build);print(seed,mode,res[mode]['similarity']['all'],flush=True)
        if mode!='learned256':del b
    # Actual support withdrawal, exact unaffected fields and local projection.
    old=learned.pin();src=parts[1][0];delta=contribution(src,learned.n,learned._radius);affected=np.flatnonzero(np.diff(delta.indptr));mask=np.ones(learned.n,bool);mask[affected]=False;before=learned._fields.copy();q2=learned.revoke(src.source,expected_pin=old);from .corpus_context_bank import project_rows
    direct=project_rows(learned._counts[affected],learned._prior,learned._projection,learned._shift);assert np.array_equal(before[mask],learned._fields[mask]) and np.array_equal(direct,learned._fields[affected]);assert lease.read(keys[common[0]],expected_basis=bp,expected_bank=old) is None
    new_lease=ProjectionQualifiedContext(basis,learned,expected_basis=bp,expected_bank=q2);valid=next(i for i in common if new_lease.read(keys[i],expected_basis=bp,expected_bank=q2)is not None);fit_source=parts[0][0];newpin=basis.withdraw(fit_source.source,expected_pin=bp,expected_source=fit_source.pin);assert new_lease.read(keys[valid],expected_basis=bp,expected_bank=q2)is None and basis.matrix(expected_pin=newpin)is None
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,tokens=tokens,articles=[len(x)for x in parts],train_seconds=train,results=res,withdrawal=dict(affected=len(affected),unaffected_exact=int(mask.sum()),local_exact=len(affected),stale_support_refused=True,projection_fit_withdrawal_refused=True))
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ASSET_DIR=a.assets;torch.set_num_threads(1);data=source_data(a.assets);docs,encoded,_,_,_,sl=source(a.assets);panels=[]
    for seed in (379101,379111,379121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,sl,docs,encoded);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='observed source-disjoint large corpus FIT-learned bipolar256 basis under stock Flat64 cue, random256/1024, exact support withdrawal and explicit projection FIT source invalidation, no inferred facts',sources=[WIKI_URL,W103_URL,'https://fh295.github.io/simlex'],wiki2_sha=WIKI_SHA,wiki103_shard_sha=W103_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
