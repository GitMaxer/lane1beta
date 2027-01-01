"""Read exact historical Blue receipts; ZERO new physical ticks.

Uses the original grounded_trace implementation and verifier from Blue's
single-window release. No fake frames are fed to a receiver or decoder.
"""
from __future__ import annotations
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from temporal_readout import Tape,encode,reverse_half,ROLE_NAMES,METHODS,stream_moment,batch_moment_reference


def load_tape(cap,extract,array,check_prefix):
    first,final=cap['first'],cap['final'];verified=check_prefix(first,final)
    frames=final['frames'];x=extract(frames)['raw'].detach().cpu().double().numpy()
    r=np.full(x.shape[:2],-1,dtype=np.int8);delt=np.zeros_like(x);ticks=tuple(f['tick'] for f in frames)
    direct=fallback=0
    for d in final['deliveries']:
        t=ticks.index(d['tick']);z=d['zone']
        if d['requested_dose']<=0:continue
        kind=d['kind'];f=frames[t]
        if d['record']!='source' and kind in ROLE_NAMES:
            r[t,z]=ROLE_NAMES.index(kind);direct+=1
        elif d['record']=='source':fallback+=1
        # Contribution of measured afferent delta to the same actual mesh
        # mass product. This is a linear decomposition of a readout input,
        # NOT a counterfactual or causal assertion about mesh cells.
        mass=float(array(f['mesh'])[array(f['final_source'])==z].sum())
        delt[t,z]=array(d['actual_delta']).reshape(-1).astype(float)*mass
    # The receipt records the CA3 fingerprint only. Never hash it into a
    # pseudo context, and never reconstruct an absent vector. Neutral gate.
    return Tape(x,r,ticks,None),Tape(delt,r,ticks,None),dict(direct=direct,fallback=fallback,verified=verified)

def diff(a,b):
    aa=float(np.linalg.norm(a));bb=float(np.linalg.norm(b));dd=float(np.linalg.norm(a-b))
    return dict(l2=dd,relative_l2=dd/max(aa,bb,1e-12),norm_a=aa,norm_b=bb)

def run(folder,release):
    sys.path.insert(0,str(release));from verify_wave import load,array,check_prefix
    from grounded_replay import extract
    results=[];torch.set_num_threads(1)
    for path in sorted(folder.glob('*_raw.json.xz')):
        stem=path.name.split('_')[0];p=folder/(stem+'.json.xz');meta=load(p)
        if meta['registered_vocab']!=50257:continue
        raw=load(path)
        for c,rc in zip(meta['cases'],raw,strict=True):
            a=rc['arms'];x,y=('balanced_relative','balanced_permuted') if 'balanced_relative' in a else ('relative','permuted_amplitude')
            caps=[a[k]['captures'][0] for k in (x,y)];loaded=[load_tape(cap,extract,array,check_prefix) for cap in caps]
            A,B=loaded[0][0],loaded[1][0];Ad,Bd=loaded[0][1],loaded[1][1]
            m=[];parity=[]
            for name,t in (('A',A),('B',B),('Ad',Ad),('Bd',Bd)):
                read,storage=stream_moment(t);batch=batch_moment_reference(t);optimized=encode(t,'moment4')
                parity.append(dict(tape=name,bitwise_exact=bool(np.array_equal(read,batch)),max_abs=float(np.max(np.abs(read-batch))),optimized_einsum_max_abs=float(np.max(np.abs(read-optimized))),storage=storage))
                if not np.array_equal(read,batch):raise AssertionError('stream/batch parity failed')
            for method in METHODS:
                fa,fb=encode(A,method),encode(B,method);da,db=encode(Ad,method),encode(Bd,method)
                rev=encode(reverse_half(A),method);scaled=encode(Tape(A.x*.5,A.role,A.ticks,A.ca3),method)
                m.append(dict(method=method,actual_arm_contrast=diff(fa,fb),delta_tape_contrast=diff(da,db),
                    detached_reverse_second_half=diff(fa,rev),detached_half_amplitude=diff(.5*fa,scaled)))
            results.append(dict(seed=meta['seed'],case=c['key'],arms=[x,y],ca3_available=False,physical_payloads_verified=True,
                                arm_counts=[v[2] for v in loaded],methods=m,stream_parity=parity))
    if len(results)!=6:raise ValueError('incomplete historical full-vocab receipt panel')
    return dict(status='actual_historical_grounded_readout_diagnostic_not_native_generation',new_native_ticks=0,
                full_vocab_owner_count=len({r['seed'] for r in results}),pairs=len(results),balanced_pairs=4,results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--release',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.receipts,a.release),indent=2,allow_nan=False))
