"""Independent actual GPT2 VSA encoder capture on HMT-64 source pin 33382ac.
No Flat checkpoint or native clock ticks. The harmonic sketch is not a
replacement for learned legacy w_proj, nor proof of semantic roles.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h

EXPECTED={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def sha(x):return hashlib.sha256(x).hexdigest()
def snapshot(enc):
 return dict(proj=sha(enc.w_proj.detach().cpu().contiguous().numpy().tobytes()),base=sha(enc.base_active_bins.detach().cpu().contiguous().numpy().tobytes()),rng=sha(torch.random.get_rng_state().numpy().tobytes()),hash_state={k:sha(v.detach().cpu().contiguous().numpy().tobytes())if torch.is_tensor(v)else v for k,v in enc.hashed_sdr.export_state_dict().items()})
def audit(seed,assets):
 for name,expected in EXPECTED.items():assert sha((assets/name).read_bytes())==expected
 enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);assert enc.vocab_size==50257
 rng=np.random.default_rng(seed);ids=list(map(int,rng.choice(2048,256,replace=False)))+list(map(int,rng.choice(np.arange(2048,50257),768,replace=False)));ids.extend([50257,99999]);rng.shuffle(ids)
 start=snapshot(enc);t=time.perf_counter();old=enc.compile_cortical_table(ids).clone();legacy_ms=(time.perf_counter()-t)*1e3;t=time.perf_counter();table=enc.compile_harmonic_microzones(ids,dtype=np.float64);hmt_ms=(time.perf_counter()-t)*1e3;after=enc.compile_cortical_table(ids)
 expected=np.stack([np.sort(enc._token_bins(x).detach().cpu().numpy(),axis=-1)for x in ids]);assert np.array_equal(expected,table.bins)and torch.equal(old,after)and start==snapshot(enc)
 pairs=rng.integers(0,len(ids),size=(2048,2));A=table.bins[pairs[:,0]];B=table.bins[pairs[:,1]];truth=np.sum(np.any(A[:,:,:,None]==B[:,:,None,:],axis=-1),axis=-1);lo,hi=h.overlap_bounds(table.coordinates[pairs[:,0]],table.coordinates[pairs[:,1]]);assert np.all((lo<=truth)&(truth<=hi))
 # Exact cyclic shift supported by addresses, not inferred semantics.
 shifts=rng.integers(-256,256,8);shifts[0]=0;rot=h.rotate(table.coordinates,shifts);direct=h.encode(h.shift_bins(table.bins,shifts));assert np.array_equal(table.coordinates[:,0],rot[:,0]);err=float(np.max(abs(rot-direct)));assert err<1e-12
 addr=[x.tobytes()for x in table.bins];geo=[x.tobytes()for x in table.coordinates];aliases=len(set(addr))-len(set(geo));assert aliases>=0
 return dict(seed=seed,vocab=enc.vocab_size,token_rows=len(ids),base_rows=256,composite_rows=768,unresolved_probe_rows=2,ids_sha=sha(np.asarray(ids,'<i8').tobytes()),actual_address_exact=len(ids),legacy_tensor_exact=True,weights_rng_hash_state_exact=True,untouched_module_exact=len(ids),fresh_equivariance_max=err,overlap_contained=int(np.count_nonzero((lo<=truth)&(truth<=hi))),overlap_total=int(truth.size),overlap_exact=int(np.count_nonzero(lo==hi)),overlap_mean_width=float(np.mean(hi-lo)),distinct_addresses=len(set(addr)),distinct_sketches=len(set(geo)),additional_exact_sketch_aliases=aliases,legacy_compile_ms=legacy_ms,hmt_compile_ms=hmt_ms,source_commit='33382acde4fa939c14cbcc735f21fd9a70aabfa2',native_ticks=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
 for seed in (11303,11317):out.append(audit(seed,a.assets));a.out.write_text(json.dumps(out,indent=2)+'\n');print(out[-1],flush=True)
