"""Detached CA3 language-address audit on a fixed public BPE encoder.
No Flat training, output decoder, learned checkpoint or runtime change.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout

PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSET_HASH={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
N=50257; M=2048; SEED=71
FIXED=((4077,6125),(2266,4314),(4171,6219),(10912,12960))

def sha_bytes(x): return hashlib.sha256(x).hexdigest()
def raw_hash(t): return sha_bytes(t.detach().cpu().contiguous().numpy().tobytes())
def analytic_bins(t):
    if type(t) is not int or t<0: raise ValueError('nonnegative exact ID required')
    return tuple(sorted({(t*2654435761)%M,(t*1597334677+31)%M,(t*381271489+97)%M}))
def group_summary(groups,n):
    sizes=collections.Counter(len(v) for v in groups.values())
    return {'ids':n,'distinct':len(groups),'aliased_ids':sum(k*v for k,v in sizes.items() if k>1),'sizes':dict(sorted(sizes.items())),
            'unordered_alias_pairs':sum(k*(k-1)//2*v for k,v in sizes.items()),'uniform_isolated_top1_ceiling':len(groups)/n}
def native_bins(t):
    x=ReadoutMath.compute_cortical_sdr2048([t],normalize=False)
    assert tuple(x.shape)==(2048,) and bool(((x==0)|(x==1)).all())
    return tuple(x.nonzero().flatten().tolist())
def precise_stats(values):
    a=np.asarray(values,dtype=np.float64)
    return {'n':int(a.size),'min':float(a.min()),'max':float(a.max()),'quantiles':{str(k):float(np.quantile(a,k)) for k in (0.01,.1,.25,.5,.75,.9,.99)},
            'cos_ge_0.9':int((a>=.9).sum()),'cos_ge_0.985':int((a>=.985).sum()),'cos_ge_0.999':int((a>=.999).sum())}

def component_trial(pair, vectors, vocab, distinct_responses):
    """Real local writer + cleanup, not integrated physical teaching or speech."""
    a,b=pair; ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,seed=SEED+1405)
    q=[torch.nn.functional.normalize(vectors[t],p=2,dim=0) for t in (a,b)]
    # These are independently declared synthetic supervision labels, not actual text semantics.
    responses=(4077,7872) if distinct_responses else (4077,4077)
    written=[]; traces=[]
    for t,x,y in zip(pair,q,responses):
        idx=ReadoutBanks._imprint_ca3_pole(ro,x,[t],[y],1.5)
        status=ro.register_episode_trace(idx,[y,50256])
        written.append(int(idx));traces.append(str(status))
    retrieved=[]
    for t,x in zip(pair,q):
        rs=ReadoutMath.compute_cortical_sdr2048([t],normalize=False)
        chosen,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,x,q_sdr2048=rs)
        retrieved.append({'query_id':t,'selected':int(ro.last_top_pole_idx),'best_score':float(ro.last_top_pole_resonance),'chosen_sha256':raw_hash(chosen),'ranked_scores':[float(p[0]) for p in poles]})
    return {'ids':list(pair),'bpe':[vocab[t] for t in pair],'source_sdr_equal':native_bins(a)==native_bins(b),'actual_cosine':float(torch.dot(q[0],q[1])),
            'response_ids':list(responses),'distinct_responses':distinct_responses,'imprinted_poles':written,'trace_status':traces,'owner_poles':int(ro.w_ca3_attractors.shape[0]),
            'stored_sdr_sha256':raw_hash(ro.w_ca3_sdr),'retrieved':retrieved,'both_resolve_own_written_pole':all(p['selected']==j for p,j in zip(retrieved,written)),
            'distinct_written_poles':written[0]!=written[1]}

def run(source,assets,out):
    actual=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if actual!=PIN: raise RuntimeError(f'wrong source pin {actual}')
    if subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip(): raise RuntimeError('tracked changes')
    fp=assets/'data/gpt2'; files={name:sha_bytes((fp/name).read_bytes()) for name in ASSET_HASH}; assert files==ASSET_HASH
    srcs=('ziwago/cognition/language/parts/readout_math.py','ziwago/core/sdr.py','ziwago/cognition/language/parts/banks.py','ziwago/cognition/language/readout.py')
    src_sha={p:sha_bytes((source/p).read_bytes()) for p in srcs}
    vocab0=json.loads((fp/'vocab.json').read_text()); vocab={int(v):k for k,v in vocab0.items()};assert set(vocab)==set(range(N))
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t0=time.monotonic(); print('source and assets qualified',flush=True)
    groups=collections.defaultdict(list); bins_all=[]
    for i in range(N):
        b=native_bins(i); assert b==analytic_bins(i);groups[b].append(i);bins_all.append(b)
    print('actual CA3 hash complete',time.monotonic()-t0,flush=True)
    encoder=CompositionalVSABPEEncoder(str(fp/'vocab.json'),str(fp/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=SEED)
    vsa_groups=collections.defaultdict(list); q_groups=collections.defaultdict(list); qraw_groups=collections.defaultdict(list); vectors=torch.empty((N,64),dtype=torch.float32)
    witness=set(range(0,N,997))|{i for p in FIXED for i in p}|{50256}; sampled=0; fallback=[]
    for i in range(N):
        # Actual native binary SDR, then identical existing projection reduction on its actual support.
        sdr=encoder.encode_token_id(i)
        idx=sdr.nonzero().flatten(); assert idx.numel()==40
        vec=encoder.w_proj[:,idx].sum(dim=-1)
        assert vec.shape==(64,) and bool(torch.isfinite(vec).all()) and float(vec.norm())>0
        vectors[i].copy_(vec)
        vsa_groups[idx.cpu().numpy().tobytes()].append(i)
        qraw_groups[vec.numpy().tobytes()].append(i)
        y=vec.clone();y[y==0]=0.;q_groups[y.numpy().tobytes()].append(i)
        if i in witness:
            actual=encoder.project_token_to_cortex(i);assert actual.numpy().tobytes()==vec.numpy().tobytes();sampled+=1
        if i>=encoder.n_base and any(x>=encoder.n_base for x in encoder.decompose_to_base_tokens(i)):fallback.append(i)
        if i and i%10000==0:print('VSA scanned',i,time.monotonic()-t0,flush=True)
    print('VSA scan finished',sampled,time.monotonic()-t0,flush=True)
    vn=torch.nn.functional.normalize(vectors,p=2,dim=1); alias_cos=[];control_cos=[]; rows=[]; maxpair=None; maxcos=-math.inf; minpair=None; mincos=math.inf
    # Deterministic paired comparison: shift second token ID by one (wrap), not independent trials.
    for ids in groups.values():
        inds=torch.tensor(ids,dtype=torch.long); x=vn[inds]; sim=x@x.t(); ri,ci=torch.triu_indices(len(ids),len(ids),offset=1)
        # Exact native normalized dot for measured high-similarity stress candidates near thresholds.
        av=sim[ri,ci].numpy().astype(np.float64);control=(x@vn[(inds+1)%N].t())[ri,ci].numpy().astype(np.float64)
        alias_cos.extend(av.tolist());control_cos.extend(control.tolist())
        for k in np.flatnonzero(av>.98).tolist():
            ta,tb=ids[int(ri[k])],ids[int(ci[k])]; c=float(torch.dot(vn[ta],vn[tb]));rows.append((ta,tb,c))
        h=int(av.argmax());m=int(av.argmin())
        if float(av[h])>maxcos:maxcos=float(av[h]);maxpair=(ids[int(ri[h])],ids[int(ci[h])])
        if float(av[m])<mincos:mincos=float(av[m]);minpair=(ids[int(ri[m])],ids[int(ci[m])])
    print('paired geometry finished',len(alias_cos),time.monotonic()-t0,flush=True)
    # Fixed pairs were declared before full geometry, extrema separately labeled geometry-selected stress.
    trials=[]
    for kind,pairs in [('fixed_alias',FIXED),('fixed_shifted_control',tuple((a,(b+1)%N) for a,b in FIXED)),('geometry_selected_extrema',(maxpair,minpair))]:
        for p in pairs:
            for distinct in (False,True):trials.append({'scope':kind,**component_trial(p,vectors,vocab,distinct)})
    assert len(alias_cos)==sum(len(v)*(len(v)-1)//2 for v in groups.values())
    # Independent actual unordered source construction; ordered tuple retains distinction but is not a semantic address.
    order_examples=[]
    for a,b in FIXED:
        x=ReadoutMath.compute_cortical_sdr2048([a,b],False);y=ReadoutMath.compute_cortical_sdr2048([b,a],False)
        order_examples.append({'tokens':[a,b],'reverse':[b,a],'same_native_hash':raw_hash(x)==raw_hash(y),'raw_hash':raw_hash(x)})
    result={'tested_source':PIN,'assets_sha256':files,'source_sha256':src_sha,'seed':SEED,'torch':torch.__version__,
            'ca3_hash':group_summary(groups,N),'mathematical_formula_match':N,'vsa_binary':group_summary(vsa_groups,N),'projection_numeric_equal':group_summary(q_groups,N),'projection_byte_equal':group_summary(qraw_groups,N),
            'direct_projection_sample_count':sampled,'unresolved_ids':fallback,'alias_cosine':precise_stats(alias_cos),'shifted_nonalias_control_cosine':precise_stats(control_cos),
            'exact_native_dot_gt_point98':rows,'max_pair':{'ids':maxpair,'bpe':[vocab[i] for i in maxpair],'matmul_cos':maxcos},'min_pair':{'ids':minpair,'bpe':[vocab[i] for i in minpair],'matmul_cos':mincos},
            'component_trials':trials,'order_examples':order_examples,'elapsed_seconds':time.monotonic()-t0,'no_training_or_runtime_change':True}
    with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print('finished',result['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.source,a.assets,a.out)
