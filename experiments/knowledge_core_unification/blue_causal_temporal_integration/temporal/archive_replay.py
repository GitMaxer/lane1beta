"""Read exact historical Blue physical receipts. No new ticks or decoder calls."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from causal_mixer import ClockScope,CausalMixer,encode,reference_batch,METHODS

def relative(a,b):
    n=float(np.linalg.norm(a-b));return dict(l2=n,relative_l2=n/max(float(np.linalg.norm(a)),float(np.linalg.norm(b)),1e-12))

def actual(tape,cap,owner,method):
    final=cap['final'];scope=ClockScope(str(owner),final['source'],int(final['revision']),int(final['start']),len(tape.ticks),tape.x.shape[1]);m=CausalMixer(scope,method)
    if tape.ticks[0]!=scope.start_tick+1:raise ValueError('recorded clock disagreement')
    for tick,x,r in zip(tape.ticks,tape.x,tape.role,strict=True):m.add(owner=scope.owner,input_source=scope.input_source,revision=scope.revision,tick=tick,frame=x,roles=r)
    out=m.finish();ref=reference_batch(tape.x,tape.role,method)
    if not np.array_equal(out,ref):raise AssertionError('canonical materialized replay mismatch')
    return out,m.storage()

def run(folder,release,prior_dir):
    sys.path[:0]=[str(release),str(prior_dir)]
    from verify_wave import load,array,check_prefix
    from grounded_replay import extract
    from actual_receipts import load_tape
    torch.set_num_threads(1);results=[];parity=0
    for path in sorted(folder.glob('*_raw.json.xz')):
        stem=path.name.split('_')[0];p=folder/(stem+'.json.xz');meta=load(p)
        if meta['registered_vocab']!=50257:continue
        raw=load(path)
        for c,rc in zip(meta['cases'],raw,strict=True):
            a=rc['arms'];names=('balanced_relative','balanced_permuted') if 'balanced_relative' in a else ('relative','permuted_amplitude')
            caps=[a[k]['captures'][0] for k in names];loaded=[load_tape(cap,extract,array,check_prefix) for cap in caps];A,Ad,ma=loaded[0];B,Bd,mb=loaded[1];m=[]
            for method in METHODS:
                fa,storage=actual(A,caps[0],meta['seed'],method);fb,_=actual(B,caps[1],meta['seed'],method)
                da,_=actual(Ad,caps[0],meta['seed'],method);db,_=actual(Bd,caps[1],meta['seed'],method);parity+=4
                h=len(A.ticks)//2;rev=np.r_[np.arange(h),np.arange(len(A.ticks)-1,h-1,-1)]
                shift=np.r_[np.arange(h),np.roll(np.arange(h,len(A.ticks)),1)]
                # Explicitly detached numeric array controls: these are NOT
                # reconstructed physical receipts or altered clock events.
                rr=encode(A.x[rev],A.role[rev],method);ss=encode(A.x[shift],A.role[shift],method);scale=encode(.5*A.x,A.role,method)
                role=np.where(A.role==-1,-1,np.array([1,0,2,4,3,5])[A.role.clip(0)])
                rp=encode(A.x,role,method)
                m.append(dict(method=method,actual_arm_contrast=relative(fa,fb),delta_tape_contrast=relative(da,db),
                    detached_reverse=relative(fa,rr),detached_shift=relative(fa,ss),
                    detached_role_permutation=relative(fa,rp),half_amplitude_max_abs=float(np.max(np.abs(.5*fa-scale))),
                    cycle_block_shift_l2=float(np.linalg.norm(fa[32:48]-ss[32:48])) if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4') else None,
                    cycle_block_norm_a=float(np.linalg.norm(fa[32:48])) if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4') else None,
                    cycle_block_norm_b=float(np.linalg.norm(fb[32:48])) if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4') else None,
                    cycle_block_actual_contrast_l2=float(np.linalg.norm(fa[32:48]-fb[32:48])) if method in ('cycle_skew','cycle_abs','open_skew','cycle_skew_h4','cycle_abs_h4') else None,
                    cycle_block_reverse_antisym_l2=float(np.linalg.norm(fa[32:48]+rr[32:48])) if method in ('cycle_skew','cycle_skew_h4') else None,
                    storage=storage))
            results.append(dict(seed=meta['seed'],key=c['key'],arms=names,counts=[ma,mb],methods=m,ca3_vector_present=False))
    if len(results)!=6:raise ValueError('historical full-vocab panel incomplete')
    return dict(status='archived_actual_grounded_tape arithmetic_only',new_native_ticks=0,pairs=len(results),canonical_parity=parity,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--release',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.receipts,a.release.resolve(),a.prior.resolve()),indent=2,allow_nan=False))
